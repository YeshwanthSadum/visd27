// Collect videos from a drag-and-drop, including whole folders (with their relative paths, which
// the server uses as camera ids: "site/dock_cam3/clip.mp4" -> camera "dock_cam3").

export interface Upload {
  file: File
  path: string
}

export const VIDEO_RE = /\.(mp4|avi|mov|mkv)$/i

type Entry = FileSystemEntry
const isFile = (e: Entry): e is FileSystemFileEntry => e.isFile
const isDir = (e: Entry): e is FileSystemDirectoryEntry => e.isDirectory

function fileOf(e: FileSystemFileEntry): Promise<File> {
  return new Promise((res, rej) => e.file(res, rej))
}

async function readAll(dir: FileSystemDirectoryEntry): Promise<Entry[]> {
  const reader = dir.createReader()
  const out: Entry[] = []
  // readEntries returns at most ~100 entries per call
  for (;;) {
    const batch = await new Promise<Entry[]>((res, rej) => reader.readEntries(res, rej))
    if (!batch.length) return out
    out.push(...batch)
  }
}

async function walk(e: Entry, prefix: string, out: Upload[]): Promise<void> {
  if (isFile(e)) {
    if (VIDEO_RE.test(e.name)) out.push({ file: await fileOf(e), path: prefix + e.name })
  } else if (isDir(e)) {
    for (const child of await readAll(e)) await walk(child, `${prefix}${e.name}/`, out)
  }
}

export async function collectDropped(dt: DataTransfer): Promise<Upload[]> {
  const entries = Array.from(dt.items)
    .map((it) => it.webkitGetAsEntry?.())
    .filter((e): e is Entry => !!e)
  const out: Upload[] = []
  if (entries.length) {
    for (const e of entries) await walk(e, '', out)
    return out
  }
  return Array.from(dt.files)
    .filter((f) => VIDEO_RE.test(f.name))
    .map((f) => ({ file: f, path: f.name }))
}

export const fromInput = (files: File[]): Upload[] =>
  files
    .filter((f) => VIDEO_RE.test(f.name))
    .map((f) => ({ file: f, path: (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name }))
