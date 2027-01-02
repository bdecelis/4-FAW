# Takes, comps, bar retakes and going back

Four ways to keep the good parts of a song, taken from [Composer](https://github.com/newyorkcompute/composer) (MIT, by newyorkcompute). We borrowed the ideas only. The code here is our own, so no Composer code or files are included.

All four work in test mode and with the real models. Only the bar retake runs a model (ACE-Step's repaint task).

## Takes at matched loudness

Every "New take", retake or comp keeps a new take on the track. Nothing is thrown away. Each take's loudness is measured once (integrated loudness in LUFS, as ITU-R BS.1770 defines it) when it is saved. Takes saved before this change are measured the first time the project opens.

With **Match take loudness** on in the transport bar (the default), each take plays at the loudness of its track's first take. When you switch takes while the song plays, you compare how they sound and not how loud they are. The adjustment is limited to 12 dB either way, and silent takes are left alone. Turn it off to hear each take at its own level. The setting is kept in the browser.

The match only changes playback. The WAV files stay as the model made them.

## Comp: the best bars of each take

When a track has two or more takes, its row shows a **Comp** button. It opens the track's takes below each other, one row each, with their waveforms.

1. Click the **Take N** buttons to hear each take on its own.
2. Click a bar on a take's row, or drag across several bars, to choose that take for those bars. The chosen bars show in green.
3. Press **Save comp as a new take**.

The comp becomes the track's active take. Each piece is levelled to the track's first take, when Match take loudness is on, and the pieces are joined with 10 ms equal-power crossfades at the bar lines. Away from the crossfades, every sample is exactly the source take's. If you open Comp again on a comp, it starts from that comp's choices.

The comp's recipe lists which take each bar came from and the gain each piece got. Its model is `faw-edit`, a registry entry for FAW's own editing. The recipe also keeps the models that made the source takes, and the licence audit checks those. So a comp of a non-commercial take still shows the warning in a commercial project.

## Retake only some bars

Drag across bars on a track's lane to select them. A **Retake bars ...** button appears on the selection. You can also open **⋯** and use **Change bars ... to ...**, where a prompt typed in the box above replaces the stem's prompt for this retake.

FAW sends the track's active take to ACE-Step's repaint task with those bars as the repaint window, then copies the bars outside the window back from the old take exactly, with 20 ms crossfades at the edges. So only the chosen bars can change. The new take becomes active and keeps the old one as its parent. Its recipe records the bar range, and the recipe view shows it.

The retake listens to what the old take listened to, so it isn't marked as made with older context. The repaint task runs on the stem alone, without the other stems playing.

API: `POST /api/projects/{id}/tracks/{track}/retake` with `{"start_bar": 4, "end_bar": 8}`. Bars count from 0 here, and `end_bar` isn't included, so this example changes bars 5 to 8 as the ruler numbers them.

## Go back to before a request

The **Go back** panel on the right lists the last 50 requests on the open project, newest first. Each entry is the song as it was just before that request. The requests saved are plan, plan edits, build, new take, bar retake, comp, import and track removal. Gain, pan, mute, solo and switching the active take aren't saved, since you can change those back directly.

**Go back** puts back the plan, the grid and every track as they were, including tracks that were removed since. Takes are never deleted, so no audio is lost. Going back is saved too, as "Before going back (...)", so you can undo it the same way. A request that changed nothing, such as one that failed, leaves no entry.

Going back never changes the project's licence mode. A commercial project stays commercial.

Going back waits while one of the project's jobs is queued or running.

API: `GET /api/projects/{id}/history`, then `POST /api/projects/{id}/history/{entry}/restore`.

## Not built yet (ideas from Composer for later)

- **Understand a sample:** find the tempo, key, chords, bass notes and drum pattern of an imported loop on the computer, let you correct them, then make parts that fit. FAW's analysis already finds tempo and the grid, and the chord check in pull request 7 finds chords per bar. This is best built after that is merged, so that there is one chord finder.
- **Hum a part:** turn a sung or hummed melody into notes, then play it on an instrument or use it to guide a stem. This needs a pitch tracker. Basic Pitch (Apache 2.0) is already in the registry, and a small YIN tracker would run with no model at all.
