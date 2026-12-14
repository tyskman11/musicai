// Gleiches, geprüftes Whisper-Protokoll wie ASMRAI und SeriesAI.  Damit können
// Browser und öffentliche Desktop-Worker auch MusicAI-Audio übernehmen.
importScripts('/whisper-task.js');
registerProject('musicai', (task, ctx) => self.runWhisperTask(task, ctx));
