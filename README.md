# Derogatory Content Detector (browser version)

Open `index.html` in Chrome or Edge (double-click works; no server, no install).
Everything runs locally in the browser.

## Tabs
1. **Type & mask** – type in the box; once about half of a word-list word is typed it is masked (`idi` -> `***`). A hidden raw copy is kept, so you can keep typing/editing. The text model also scores the whole sentence.
2. **Video -> text -> mask** – choose a video: speech -> Whisper (in browser) -> full transcript -> derogatory words masked. Speech model labels each segment; action model labels the clip.
3. **Train models** – text, speech, action. Starter data is built in. Add your own data (CSV `text,label` or clips/folders named by label) and press Train.
4. **Word list** – words to mask (one per line).

## Notes
- Speech-to-text needs internet the first time (library from jsDelivr, Whisper model from Hugging Face; cached afterwards).
- Models/data are stored in this browser's localStorage; use Download model / Export CSV to keep copies.
- Action model = motion fingerprint baseline. "Load demo data" is SYNTHETIC; replace it with real clips.
- Small data -> rough accuracy numbers. Use as a review aid.

## Offline voice-to-text with your ffmpeg (optional)
1. `pip install faster-whisper` (ffmpeg must be on PATH)
2. Double-click `start_local_helper.bat` (Windows) or run `./start_local_helper.sh`
3. In tab 2, choose **Local helper — ffmpeg + faster-whisper** and press Analyse video.

## Word mask on the video (new)
Tab 2 -> "Word mask on the video": wherever a word is masked in the transcript, the video is blurred and muted for 2 seconds (0.5 s before the word starts). Works without the action model.
Press **Generate masked video** to record a NEW masked copy (.webm, plays once in real time). To get an .mp4: `ffmpeg -i masked_x.webm masked_x.mp4`.
Exact word times need the "Local helper" speech option (faster-whisper); the browser Whisper option estimates them (about ±1 s).

### Masked video now includes the transcript
"Generate masked video" also burns the masked transcript (words shown as ***) as captions. It works even when no word is masked (captions only). You can also download the captions (.srt) and use the ffmpeg command shown in the page to produce an .mp4.

## One-video flow
1. Tab 3: train the action model (your real clips, or the demo data to try it).
2. Tab 2: upload ONE video -> Analyse video.
3. Press "Generate masked video": derogatory action parts are blurred, words from the word list are masked as *** in the captions (and blurred/muted 2 s in the video), normal words are shown as they are.

## Teaching the action model with YOUR video
Tab 3 -> Action model -> "Label part of one video": pick the video, enter from/to seconds and a label
(e.g. 6 to 9 = derogatory_action; the calm parts = neutral; each part >= 3 s), press "Add labelled part",
then "Train action model". Repeat with more videos for better results. Then analyse in tab 2.
While the video plays: text shows under it, derogatory words are muted as spoken, derogatory action is blurred.
