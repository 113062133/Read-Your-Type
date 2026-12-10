class KeyboardPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super()
    this.buffer = new Float32Array(1024)
    this.used = 0
    this.finished = false
    this.port.onmessage = ({ data }) => {
      if (data !== 'flush' || this.finished) return
      this.finished = true
      if (this.used) this.send(this.buffer.slice(0, this.used))
      this.port.postMessage(null)
    }
  }

  send(samples) {
    const buffer = samples.buffer
    this.port.postMessage(buffer, [buffer])
  }

  process(inputs) {
    if (this.finished) return false
    const samples = inputs[0]?.[0]
    if (!samples) return true
    let offset = 0
    while (offset < samples.length) {
      const count = Math.min(samples.length - offset, this.buffer.length - this.used)
      this.buffer.set(samples.subarray(offset, offset + count), this.used)
      this.used += count
      offset += count
      if (this.used === this.buffer.length) {
        this.send(this.buffer)
        this.buffer = new Float32Array(1024)
        this.used = 0
      }
    }
    return true
  }
}

registerProcessor('keyboard-pcm', KeyboardPcmProcessor)
