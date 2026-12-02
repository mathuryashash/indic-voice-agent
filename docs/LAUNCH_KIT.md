# Launch kit: getting real students to try Vidya Saathi

Landing page: https://mathuryashash.github.io/indic-voice-agent/
QR code (points at the landing page): [qr_landing.png](qr_landing.png)

The landing page wakes the free Render server while the student reads it, so the first click is not a 20-60 s blank wait.

## 1. Tag every group link

Add `?src=<group-tag>` to the link you post in each group. The landing page passes the tag to the app, and the app counts
visits and turns per tag. Tags are lowercased, only `a-z 0-9 - _` are kept, max 24 characters.

| Where you post | Link |
|---|---|
| RVITM ISE 7th sem A | `https://mathuryashash.github.io/indic-voice-agent/?src=rvitm-ise7a` |
| RVITM ISE 7th sem B | `https://mathuryashash.github.io/indic-voice-agent/?src=rvitm-ise7b` |
| VTU wide group | `https://mathuryashash.github.io/indic-voice-agent/?src=vtu-wide` |
| Telegram channel | `https://mathuryashash.github.io/indic-voice-agent/?src=tg` |

Make one tag per place so you can see which group actually used it. A tag is just a label in a counter; it identifies a
group, not a person. The QR code has no tag (it counts as `direct`); to get a tagged QR, run
`python -c "import qrcode; qrcode.make('<tagged link>').save('qr.png')"`.

## 2. Messages (copy, paste, edit the link)

Data note used in all three: questions and answers are not stored; only anonymous counts are kept. Voice or text does go to
Groq / NVIDIA to produce the answer. Current data covers ISE (2022 scheme) semesters 5-8, so say so.

**English**

> Hi all, I built a free student project called Vidya Saathi. You can ask it by voice or text, in Hindi, Kannada or English, about VTU exam dates, syllabus, credits and SGPA (ISE 2022 scheme, sem 5-8 for now). It runs on a free server, so the first open can take up to a minute. I don't store your questions or answers, I only count how many people use it. If it gets something wrong, please tell me so I can fix it: <LINK>

**हिन्दी**

> नमस्ते! मैंने Vidya Saathi नाम का एक मुफ़्त स्टूडेंट प्रोजेक्ट बनाया है। इसमें आप हिंदी, कन्नड़ या अंग्रेज़ी में बोलकर या लिखकर VTU की परीक्षा तारीख़ें, सिलेबस, क्रेडिट और SGPA पूछ सकते हैं (अभी ISE 2022 स्कीम, सेमेस्टर 5-8)। यह फ़्री सर्वर पर चलता है, इसलिए पहली बार खुलने में एक मिनट तक लग सकता है। आपके सवाल या जवाब सेव नहीं होते, सिर्फ़ यह गिनती होती है कि कितने लोगों ने इस्तेमाल किया। कुछ ग़लत लगे तो मुझे बताइए: <LINK>

**ಕನ್ನಡ**

> ನಮಸ್ಕಾರ! ನಾನು Vidya Saathi ಎಂಬ ಉಚಿತ ವಿದ್ಯಾರ್ಥಿ ಪ್ರಾಜೆಕ್ಟ್ ಮಾಡಿದ್ದೇನೆ. ಕನ್ನಡ, ಹಿಂದಿ ಅಥವಾ ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ ಮಾತನಾಡಿ ಅಥವಾ ಬರೆದು VTU ಪರೀಕ್ಷೆ ದಿನಾಂಕ, ಸಿಲಬಸ್, ಕ್ರೆಡಿಟ್ ಮತ್ತು SGPA ಕೇಳಬಹುದು (ಸದ್ಯಕ್ಕೆ ISE 2022 ಸ್ಕೀಮ್, ಸೆಮಿಸ್ಟರ್ 5-8). ಇದು ಉಚಿತ ಸರ್ವರ್‌ನಲ್ಲಿ ನಡೆಯುವುದರಿಂದ ಮೊದಲ ಬಾರಿ ತೆರೆಯಲು ಒಂದು ನಿಮಿಷದವರೆಗೆ ಬೇಕಾಗಬಹುದು. ನಿಮ್ಮ ಪ್ರಶ್ನೆ ಅಥವಾ ಉತ್ತರಗಳನ್ನು ನಾನು ಉಳಿಸುವುದಿಲ್ಲ; ಎಷ್ಟು ಜನ ಬಳಸಿದರು ಎಂಬ ಸಂಖ್ಯೆಯನ್ನು ಮಾತ್ರ ಎಣಿಸುತ್ತೇನೆ. ತಪ್ಪಿದ್ದರೆ ದಯವಿಟ್ಟು ತಿಳಿಸಿ: <LINK>

Have a Kannada or Hindi speaker read the two translations once before posting; they are plain wording but not proofread by a native speaker.

## 3. Reading the numbers

Set the Render env var `STATS_TOKEN` to a long random string (Render dashboard > vidya-saathi > Environment), then open
`https://vidya-saathi-94bp.onrender.com/stats?token=<that string>` (or send an `x-stats-token` header). Without the env var
the endpoint answers 404.

It returns, per day: `total` (sessions, turns), `src` (visits per share tag), `src_turns`, `language`, `tool`, `kind`
(voice or text), `key_mode` (shared key or own Groq key), `outcome` and `feedback` (thumbs). Each turn also writes one log
line starting with `TURN ` (JSON: day, src, kind, language, tools, key mode, ok, seconds, provider) to the Render logs.

Honest limits:
- Counters are in memory. They reset on every restart or sleep of the free instance. Render's log search is the only
  durable record on the free plan, and it keeps only a short history. Copy the numbers out into a note or spreadsheet
  every few days, and screenshot them before you put a figure on a resume.
- A durable option needs storage that survives restarts: a free Postgres/Redis (e.g. Neon, Upstash) or a small file store
  with a persistent disk (paid on Render). The code change is small: write each `TURN` record to that store instead of the
  in-memory Counter.
- "Sessions" are WebSocket connections, so one student reopening the page counts again. It is not a unique-user count,
  because no user id or IP is stored. Say "sessions" or "questions asked", not "users", unless you can back it up.
- The shared key has a limit of 5 turns per IP per day and 150 per day overall (`SHARED_TURNS_PER_IP`,
  `SHARED_TURNS_PER_DAY`), so a busy launch day will hit the cap and ask students for their own free Groq key.
