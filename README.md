# avatar-agent

음성으로 대화하는 실시간 3D 아바타입니다. 음성 인식, 음성 합성, 아바타 렌더링은 모두 내 PC에서 돌고, 대화 생성만 Claude API를 씁니다.

![실행 화면](docs/screenshot.jpg)

```
마이크 ─► 음성 구간 감지(Silero VAD) ─► 음성 인식(faster-whisper)
                                              │
브라우저 아바타 ◄─ 음성 합성(Supertonic) ◄─ Claude API (문장 단위 스트리밍)
(TalkingHead + HeadAudio 립싱크)
```

| 역할 | 사용 기술 | 실행 위치 | 비용 |
|---|---|---|---|
| 음성 구간 감지 | Silero VAD (ONNX) | 로컬 | 무료 |
| 음성 인식 | faster-whisper | 로컬 | 무료 |
| 대화 생성 | Claude API | 클라우드 | 사용량 과금 |
| 음성 합성 | Supertonic 3 (한국어 지원) | 로컬 | 무료 |
| 아바타·립싱크 | TalkingHead, HeadAudio, three.js | 브라우저 | 무료 |

## 준비물

- Python 3.10 이상
- Chrome (또는 Edge)
- Claude API 키: <https://platform.claude.com>
- 디스크 여유 공간 약 3GB (모델, 아바타)
- NVIDIA GPU가 있으면 음성 인식이 훨씬 빠릅니다. 없어도 CPU로 동작합니다.

## 설치

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
python scripts/setup.py
```

`setup.py`는 `.env` 파일을 만들고, 샘플 아바타와 음성 모델을 내려받은 뒤, 합성한 음성을 다시 인식해 보는 자체 점검까지 합니다.

그다음 Claude 인증을 설정합니다. 둘 중 하나면 됩니다.

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`ant` CLI 로그인을 쓰거나, `.env`의 `ANTHROPIC_API_KEY`에 API 키를 넣습니다. Claude 연결만 따로 확인하려면:

```bash
python scripts/setup.py --skip-models --test-claude
```

## 실행

```bash
python -m server
```

Chrome에서 <http://127.0.0.1:8000> 을 열고 **대화 시작**을 누른 뒤 말을 걸면 됩니다. 글자로 입력해도 됩니다.

- 아바타가 말하는 도중에 말을 걸면 아바타가 멈추고 듣습니다.
- 스피커를 쓰면 아바타 목소리가 마이크로 들어가 스스로 말을 끊을 수 있습니다. 이어폰을 쓰거나 `.env`에서 `BARGE_IN=false`로 두세요.
- 화면 왼쪽 위에 단계별 지연 시간(인식, LLM 첫 글자, 첫 음성)이 표시됩니다.

### 키와 모델 없이 화면만 확인하기

```bash
STT_PROVIDER=mock LLM_PROVIDER=mock TTS_PROVIDER=mock python -m server
```

### 문제가 생기면

- **GPU가 있는데 CPU로 전환된다는 로그가 나올 때**: CUDA 12와 cuDNN 9 라이브러리가 필요합니다. Linux에서는 `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`로 설치할 수 있습니다.
- **응답이 느릴 때**: 왼쪽 위 지연 시간에서 어느 단계가 느린지 확인합니다. LLM이 느리면 `CLAUDE_MODEL=claude-haiku-5-5`, 인식이 느리면 `STT_MODEL=base`, 합성이 느리면 `TTS_STEPS`를 낮춥니다.
- **마이크가 안 될 때**: 주소가 `localhost` 또는 `127.0.0.1`인지, Chrome 주소창의 마이크 권한이 허용인지 확인합니다.

## 설정 (.env)

| 변수 | 기본값 | 설명 |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-6` | 더 빠르고 저렴하게 쓰려면 `claude-haiku-5-5` 또는 `claude-sonnet-5-6` |
| `CLAUDE_EFFORT` | `low` | 높일수록 깊게 생각하지만 응답이 늦어집니다 |
| `PERSONA` | 내장 프롬프트 | 아바타의 성격과 역할 |
| `STT_MODEL` | `auto` | GPU가 있으면 `large-v3-turbo`, 없으면 `small` |
| `TTS_VOICE` | `F1` | `M1`~`M5`, `F1`~`F5` |
| `TTS_SPEED` / `TTS_STEPS` | `1.05` / `5` | 말 빠르기 / 합성 품질 |
| `BARGE_IN` | `true` | 말 끊기 허용 |
| `VAD_SILENCE_MS` | `600` | 말이 끝났다고 보는 침묵 길이 |
| `AVATAR_FILE` | 최근 받은 것 | `web/avatars` 안의 파일 이름 |

기본 모델인 Claude Opus 5.6은 조직의 데이터 보존 설정이 30일 이상이어야 합니다. 안전 분류기가 요청을 거절하면 API가 다른 모델로 자동 재시도하도록 켜 두었습니다(`CLAUDE_FALLBACKS=off`로 끌 수 있음).

## 아바타 바꾸기

샘플 아바타:

```bash
python scripts/setup.py --skip-models --avatar vroid
```

| 이름 | 스타일 | 라이선스 |
|---|---|---|
| `mpfb` (기본) | 실사풍 | CC0 |
| `vroid` | 애니풍 | 비상업적 용도 |
| `brunette` | 반실사 | CC BY-NC 4.0 |

직접 만든 아바타를 쓰려면 GLB 파일을 `web/avatars/`에 넣고 `AVATAR_FILE`에 파일 이름을 적습니다. Mixamo 호환 리그와 ARKit, Oculus viseme 블렌드셰이프가 있어야 합니다. 만드는 방법은 [TalkingHead 문서](https://github.com/met4citizen/TalkingHead#appendix-a-create-your-own-3d-avatar)를 참고하세요. 같은 이름의 `.json` 파일을 옆에 두면 TalkingHead `showAvatar` 옵션(`body`, `baseline` 등)을 지정할 수 있습니다.

## 개발

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

```
server/
  main.py       FastAPI 앱, 웹소켓 엔드포인트
  session.py    대화 한 건의 흐름 (듣기 → 인식 → 생성 → 합성, 말 끊기)
  vad.py        음성 구간 감지
  stt.py        음성 인식
  llm.py        Claude 스트리밍
  tts.py        음성 합성
  textchunk.py  스트리밍 텍스트를 문장으로 자르기
web/            브라우저 화면 (빌드 과정 없음)
scripts/setup.py
```

다른 기기(휴대폰 등)에서 접속하려면 `HOST=0.0.0.0`으로 두되, 브라우저는 HTTPS 또는 localhost에서만 마이크를 허용하므로 HTTPS 프록시가 필요합니다.

## 라이선스 참고

`web/vendor`의 three.js, TalkingHead, HeadAudio와 `server/assets`의 Silero VAD는 MIT 라이선스입니다. Supertonic 모델은 OpenRAIL 계열 라이선스이니 공개·상업적 사용 전에 조건을 확인하세요.
