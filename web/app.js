import { TalkingHead } from "talkinghead";
import { HeadAudio } from "headaudio";

const $ = (id) => document.getElementById(id);
const el = {
  avatar: $("avatar"), status: $("status"), metrics: $("metrics"), overlay: $("overlay"),
  overlayMsg: $("overlay-msg"), start: $("start"), log: $("log"), controls: $("controls"),
  mic: $("mic"), text: $("text"), stop: $("stop"),
};
const STATE_LABEL = {
  loading: "불러오는 중", listening: "듣는 중", hearing: "말씀 듣는 중",
  thinking: "생각하는 중", speaking: "말하는 중", error: "연결 끊김",
};

let head, ws, config;
let micStream, micCtx, micOn = true;
let responseId = 0;        // id of the reply currently being played
let lastAssistant = null;  // log bubble that the current reply appends to
let serverState = "listening";
let playing = false;        // audio is coming out of the speakers right now
let replyComplete = true;   // the server has sent the whole reply

function setStatus(state) {
  el.status.dataset.state = state;
  el.status.textContent = STATE_LABEL[state] || state;
}

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  el.log.append(div);
  while (el.log.children.length > 40) el.log.firstChild.remove();
  el.log.scrollTop = el.log.scrollHeight;
  return div;
}

// ---- avatar ---------------------------------------------------------------
async function loadAvatar() {
  config = await (await fetch("api/config")).json();
  if (!config.avatar) {
    el.overlayMsg.textContent =
      "아바타 파일이 없습니다. 터미널에서 python scripts/setup.py 를 실행한 뒤 새로고침해 주세요.";
    return;
  }
  // The audio context runs at the TTS sample rate so PCM chunks play back unresampled.
  const audioCtx = new AudioContext({ sampleRate: config.tts_sample_rate });
  head = new TalkingHead(el.avatar, {
    audioCtx,
    lipsyncModules: [],          // lip-sync comes from the audio itself (HeadAudio)
    cameraView: "upper",
    cameraRotateEnable: false,
    modelFPS: 30,
    avatarIdleEyeContact: 0.4,
    avatarSpeakingEyeContact: 0.7,
  });
  await head.showAvatar({ ...config.avatar.options, url: config.avatar.url, lipsyncLang: "en" }, (ev) => {
    if (ev.lengthComputable) {
      el.overlayMsg.textContent = `아바타를 불러오는 중입니다… ${Math.round((ev.loaded / ev.total) * 100)}%`;
    }
  });
  window.head = head; // handy for debugging in the console
  el.overlayMsg.textContent = "준비됐습니다. 시작을 누르고 말을 걸어 보세요.";
  el.start.disabled = false;
}

async function setupLipsync() {
  await head.audioCtx.audioWorklet.addModule("vendor/headaudio/headworklet.min.mjs");
  const headaudio = new HeadAudio(head.audioCtx, {
    parameterData: { vadGateActiveDb: -40, vadGateInactiveDb: -60 },
  });
  await headaudio.loadModel("vendor/headaudio/model-en-mixed.bin");
  head.audioStreamGainNode.connect(headaudio);   // streamed speech -> viseme detector
  headaudio.onvalue = (key, value) => {
    if (head.mtAvatar[key]) Object.assign(head.mtAvatar[key], { newvalue: value, needsUpdate: true });
  };
  head.opt.update = headaudio.update.bind(headaudio);
  let lastEnded = 0;
  headaudio.onended = () => { lastEnded = Date.now(); };
  headaudio.onstarted = () => {
    if (Date.now() - lastEnded > 400) { head.lookAtCamera(500); head.speakWithHands(); }
  };
}

// ---- microphone -----------------------------------------------------------
async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  micCtx = new AudioContext();
  await micCtx.audioWorklet.addModule("mic-worklet.js");
  const node = new AudioWorkletNode(micCtx, "mic-capture");
  node.port.onmessage = (e) => {
    if (micOn && ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
  };
  micCtx.createMediaStreamSource(micStream).connect(node);
}

function setMic(on) {
  micOn = on;
  el.mic.setAttribute("aria-pressed", String(on));
  el.mic.textContent = on ? "마이크 켜짐" : "마이크 꺼짐";
  if (micStream) micStream.getAudioTracks().forEach((t) => { t.enabled = on; });
}

// ---- server connection ----------------------------------------------------
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}${location.pathname.replace(/[^/]*$/, "")}ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => (typeof e.data === "string" ? onServerMessage(JSON.parse(e.data)) : onServerAudio(e.data));
  ws.onclose = () => {
    setStatus("error");
    try { head.streamInterrupt(); } catch {}
    setTimeout(connect, 1500);
  };
}

function onServerAudio(buffer) {
  head.streamAudio({ audio: buffer });
}

function onServerMessage(msg) {
  switch (msg.type) {
    case "ready":
      console.info("providers", msg.providers);
      break;
    case "state":
      serverState = msg.value;
      setStatus(msg.value);
      break;
    case "vad":
      if (msg.speaking) setStatus("hearing");
      else setStatus(serverState);
      break;
    case "user_text":
      addMessage("user", msg.text);
      lastAssistant = null;
      break;
    case "audio_start":
      responseId = msg.id;
      replyComplete = false;
      lastAssistant = null;
      break;
    case "assistant_text":
      if (lastAssistant) lastAssistant.textContent += " " + msg.text;
      else lastAssistant = addMessage("assistant", msg.text);
      el.log.scrollTop = el.log.scrollHeight;
      break;
    case "audio_end":
      replyComplete = true;
      head.streamNotifyEnd();
      // Playback may already have run dry before the server finished the reply.
      if (!playing) send({ type: "playback_end", id: responseId });
      break;
    case "interrupt":
      replyComplete = true;
      head.streamInterrupt();
      lastAssistant = null;
      break;
    case "metrics": {
      const parts = [];
      if (msg.stt_ms != null) parts.push(`인식 ${msg.stt_ms}ms`);
      if (msg.llm_first_ms != null) parts.push(`LLM ${msg.llm_first_ms}ms`);
      if (msg.first_audio_ms != null) parts.push(`첫 음성 ${msg.first_audio_ms}ms`);
      el.metrics.textContent = parts.join(" · ");
      break;
    }
    case "error":
      addMessage("error", msg.message);
      break;
  }
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

// ---- start ----------------------------------------------------------------
async function start() {
  el.start.disabled = true;
  try {
    await head.audioCtx.resume();
    await head.streamStart(
      { sampleRate: config.tts_sample_rate, lipsyncType: "visemes", waitForAudioChunks: true },
      () => { playing = true; },
      () => {
        playing = false;
        if (replyComplete) send({ type: "playback_end", id: responseId });
      },
    );
    await setupLipsync();
  } catch (err) {
    console.error(err);
    el.overlayMsg.textContent = "오디오를 시작하지 못했습니다: " + err.message;
    el.start.disabled = false;
    return;
  }
  try {
    await startMic();
  } catch (err) {
    console.warn("mic unavailable", err);
    setMic(false);
    el.mic.disabled = true;
    addMessage("error", "마이크를 쓸 수 없어 글자 입력만 가능합니다. 브라우저 마이크 권한을 확인해 주세요.");
  }
  connect();
  el.overlay.hidden = true;
  el.text.focus();
}

el.start.addEventListener("click", start);
el.mic.addEventListener("click", () => setMic(!micOn));
el.stop.addEventListener("click", () => send({ type: "interrupt" }));
el.controls.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = el.text.value.trim();
  if (!text) return;
  send({ type: "text", text });
  el.text.value = "";
});
document.addEventListener("visibilitychange", () => {
  if (!head) return;
  if (document.visibilityState === "visible") head.start(); else head.stop();
});

loadAvatar().catch((err) => {
  console.error(err);
  el.overlayMsg.textContent = "아바타를 불러오지 못했습니다: " + err.message;
});
