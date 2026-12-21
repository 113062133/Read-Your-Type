/** At most one request at a time; retain only the newest pending snapshot. */
export class LatestCorrectionQueue<T> {
  private pending: T | undefined
  private running = false
  private stopped = false
  private timer: ReturnType<typeof setTimeout> | undefined
  private run: (snapshot: T) => Promise<void>
  private onError: (error: unknown) => void
  private delayMs: number

  constructor(
    run: (snapshot: T) => Promise<void>,
    onError: (error: unknown) => void,
    delayMs = 400,
  ) { this.run = run; this.onError = onError; this.delayMs = delayMs }

  clearPending() { this.pending = undefined }

  submit(snapshot: T) {
    if (this.stopped) return
    this.pending = snapshot
    this.schedule()
  }

  private schedule() {
    // New keystrokes do not reset the timer, so continuous typing still triggers correction.
    if (this.running || this.timer !== undefined || this.stopped) return
    this.timer = setTimeout(() => {
      this.timer = undefined
      void this.process()
    }, this.delayMs)
  }

  private async process() {
    if (this.stopped || this.pending === undefined) return
    const snapshot = this.pending
    this.pending = undefined
    this.running = true
    try { await this.run(snapshot) }
    catch (error) { if (!this.stopped) this.onError(error) }
    finally {
      this.running = false
      if (this.pending !== undefined) this.schedule()
    }
  }

  dispose() {
    this.stopped = true
    this.pending = undefined
    if (this.timer !== undefined) clearTimeout(this.timer)
  }
}
