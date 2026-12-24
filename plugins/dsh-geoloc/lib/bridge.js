/**
 * Lazy persistent stdio bridge to `python -u -m geoloc_tool.mcp_server`.
 * Uses MCP JSON-RPC 2.0 newline-delimited framing over UTF-8 pipes.
 * Supports zero-hardcoded-path runtime resolution & stderr ring-buffer diagnostics.
 * @module dsh-geoloc/bridge
 */
import { spawn } from 'node:child_process';
import path from 'node:path';
import readline from 'node:readline';
import { defaultDataDir, resolveLocatorRoot, resolvePythonPath } from './runtime.js';

const STDERR_RING_MAX = 2048;

export class PythonMcpBridge {
    /**
     * @param {{ pythonPath?: string, locatorRoot?: string, dataDir?: string, hfHome?: string, defaultTimeoutMs?: number }} [opts]
     */
    constructor(opts = {}) {
        this.configuredPython = opts.pythonPath || '';
        this.configuredRoot = opts.locatorRoot || '';
        this.dataDir = (opts.dataDir || '').trim() || defaultDataDir();
        this.explicitHfHome = opts.hfHome || '';
        this.defaultTimeoutMs = opts.defaultTimeoutMs ?? 180_000;
        this.proc = null;
        this.rl = null;
        this.initPromise = null;
        this.nextId = 1;
        this.stderrBuf = '';
        /** @type {Map<number, { resolve: Function, reject: Function, timer: NodeJS.Timeout, cleanupAbort?: Function }>} */
        this.pending = new Map();
        this.closed = false;
    }

    async _ensureStarted() {
        if (this.closed) {
            throw new Error('dsh-geoloc bridge has been disposed');
        }
        if (this.initPromise) {
            return this.initPromise;
        }
        this.initPromise = this._startAndHandshake().catch((err) => {
            this.initPromise = null;
            this._killProc();
            throw err;
        });
        return this.initPromise;
    }

    _appendStderr(chunk) {
        this.stderrBuf += chunk.toString('utf8');
        if (this.stderrBuf.length > STDERR_RING_MAX) {
            this.stderrBuf = this.stderrBuf.slice(-STDERR_RING_MAX);
        }
    }

    async _startAndHandshake() {
        const locatorRoot = resolveLocatorRoot(this.configuredRoot);
        const pythonPath = resolvePythonPath(this.configuredPython, this.dataDir);
        const hfHome = this.explicitHfHome || process.env.HF_HOME || path.join(this.dataDir, 'hf_cache');
        const cacheDir = process.env.GEOLOC_CACHE_DIR || path.join(this.dataDir, 'cache');

        const env = {
            ...process.env,
            PYTHONPATH: locatorRoot,
            GEOLOC_DATA_DIR: this.dataDir,
            GEOLOC_CACHE_DIR: cacheDir,
            HF_HOME: hfHome,
            PYTHONUTF8: '1',
        };
        this.stderrBuf = '';
        const proc = spawn(pythonPath, ['-u', '-m', 'geoloc_tool.mcp_server'], {
            cwd: locatorRoot,
            env,
            stdio: ['pipe', 'pipe', 'pipe'],
            windowsHide: true,
        });
        this.proc = proc;

        // Keep stderr drained and keep the tail for diagnostics on unexpected exit.
        proc.stderr?.on('data', (chunk) => this._appendStderr(chunk));

        proc.on('exit', (code, signal) => {
            const tail = this.stderrBuf.trim();
            const suffix = tail ? ` | stderr: ${tail.slice(-500)}` : '';
            const err = new Error(`geoloc mcp_server exited (code=${code}, signal=${signal})${suffix}`);
            this._rejectAll(err);
            this.proc = null;
            this.rl = null;
            this.initPromise = null;
        });

        proc.on('error', (err) => {
            this._rejectAll(err);
            this.proc = null;
            this.rl = null;
            this.initPromise = null;
        });

        const rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
        this.rl = rl;
        rl.on('line', (line) => this._handleLine(line));

        await this._sendRequest('initialize', {
            protocolVersion: '2024-11-05',
            capabilities: {},
            clientInfo: { name: 'dsh-geoloc', version: '0.3.0' },
        }, 30_000);

        this._sendNotification('notifications/initialized', {});
    }

    _handleLine(line) {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg;
        try {
            msg = JSON.parse(trimmed);
        } catch {
            return;
        }
        const id = msg?.id;
        if (typeof id !== 'number' || !this.pending.has(id)) return;
        const entry = this.pending.get(id);
        this.pending.delete(id);
        clearTimeout(entry.timer);
        entry.cleanupAbort?.();
        if (msg.error) {
            entry.reject(new Error(`MCP error ${msg.error.code}: ${msg.error.message}`));
        } else {
            entry.resolve(msg.result);
        }
    }

    _sendNotification(method, params) {
        if (!this.proc?.stdin?.writable) return;
        const payload = JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n';
        this.proc.stdin.write(payload, 'utf8');
    }

    _sendRequest(method, params, timeoutMs, signal) {
        if (!this.proc?.stdin?.writable) {
            return Promise.reject(new Error('geoloc mcp_server stdin is not writable'));
        }
        if (signal?.aborted) {
            return Promise.reject(signal.reason ?? new Error('aborted'));
        }
        const id = this.nextId++;
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                if (!this.pending.has(id)) return;
                const entry = this.pending.get(id);
                this.pending.delete(id);
                entry.cleanupAbort?.();
                reject(new Error(`dsh-geoloc RPC timeout after ${timeoutMs}ms (${method})`));
            }, timeoutMs);

            let cleanupAbort;
            if (signal && typeof signal.addEventListener === 'function') {
                const onAbort = () => {
                    if (!this.pending.has(id)) return;
                    this.pending.delete(id);
                    clearTimeout(timer);
                    reject(signal.reason ?? new Error(`dsh-geoloc RPC aborted (${method})`));
                };
                signal.addEventListener('abort', onAbort, { once: true });
                cleanupAbort = () => signal.removeEventListener('abort', onAbort);
            }

            this.pending.set(id, { resolve, reject, timer, cleanupAbort });
            const payload = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n';
            this.proc.stdin.write(payload, 'utf8');
        });
    }

    _rejectAll(err) {
        for (const [, entry] of this.pending) {
            clearTimeout(entry.timer);
            entry.cleanupAbort?.();
            entry.reject(err);
        }
        this.pending.clear();
    }

    _killProc() {
        try {
            this.rl?.close();
        } catch {
            // ignore
        }
        this.rl = null;
        if (this.proc && !this.proc.killed) {
            try {
                this.proc.kill();
            } catch {
                // ignore
            }
        }
        this.proc = null;
    }

    /**
     * Call one MCP tool and return its parsed structured JSON object.
     * @param {string} name
     * @param {Record<string, unknown>} args
     * @param {{ signal?: AbortSignal, timeoutMs?: number }} [opts]
     */
    async callTool(name, args, opts = {}) {
        await this._ensureStarted();
        const timeoutMs = opts.timeoutMs ?? this.defaultTimeoutMs;
        const result = await this._sendRequest('tools/call', { name, arguments: args }, timeoutMs, opts.signal);
        if (result?.isError) {
            const errText = result?.content?.[0]?.text ?? `tool ${name} failed`;
            throw new Error(errText);
        }
        if (result?.structuredContent && typeof result.structuredContent === 'object') {
            return result.structuredContent;
        }
        const text = result?.content?.[0]?.text;
        if (typeof text === 'string') {
            return JSON.parse(text);
        }
        return {};
    }

    close() {
        this.closed = true;
        this._rejectAll(new Error('dsh-geoloc bridge closed'));
        this._killProc();
    }
}
