/**
 * Zero-hardcoded-path Python runtime resolver and auto-bootstrapper for `dsh-geoloc`.
 * Uses the embedded `./python/geoloc_tool` core by default and stores managed venv/cache
 * under `dataDir` (default `~/.dsh-geoloc`).
 * @module dsh-geoloc/runtime
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PKG_ROOT = path.resolve(__dirname, '..');
const CORE_DEPS = ['Pillow>=10.0', 'numpy>=1.23,<3', 'requests>=2.28'];
const READY_MARKER = '.geoloc_core_ready';

export function defaultDataDir() {
    return (process.env.GEOLOC_DATA_DIR || '').trim() || path.join(os.homedir(), '.dsh-geoloc');
}

export function resolveLocatorRoot(configRoot = '', pkgRoot = PKG_ROOT) {
    const explicit = String(configRoot || '').trim();
    if (explicit) return path.resolve(explicit);

    const embedded = path.join(pkgRoot, 'python');
    if (fs.existsSync(path.join(embedded, 'geoloc_tool', 'mcp_server.py'))) {
        return embedded;
    }
    return path.resolve(pkgRoot, '../..');
}

function venvPythonPath(venvDir) {
    return process.platform === 'win32'
        ? path.join(venvDir, 'Scripts', 'python.exe')
        : path.join(venvDir, 'bin', 'python');
}

function canImportCore(pythonBin) {
    try {
        const res = spawnSync(
            pythonBin,
            ['-c', 'import PIL, numpy, requests'],
            { stdio: 'ignore', windowsHide: true, timeout: 15_000 },
        );
        return res.status === 0;
    } catch {
        return false;
    }
}

function probeSystemPython() {
    const candidates = process.platform === 'win32'
        ? [
            ['py', ['-3.11']],
            ['py', ['-3.12']],
            ['py', ['-3.10']],
            ['py', ['-3']],
            ['python3', []],
            ['python', []],
        ]
        : [
            ['python3', []],
            ['python', []],
        ];

    for (const [cmd, prefix] of candidates) {
        try {
            const res = spawnSync(
                cmd,
                [...prefix, '-c', 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}")'],
                { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true, timeout: 10_000 },
            );
            if (res.status !== 0 || !res.stdout) continue;
            const line = res.stdout.trim().split(/\r?\n/).pop() || '';
            const [verStr, exePath] = line.split('|');
            if (!verStr || !exePath) continue;
            if (process.platform === 'win32' && exePath.toLowerCase().includes('windowsapps')) continue;
            const [major, minor] = verStr.split('.').map(Number);
            if (major > 3 || (major === 3 && minor >= 10)) {
                return { cmd, prefix, exePath, version: verStr };
            }
        } catch {
            // continue probing
        }
    }
    return null;
}

function bootstrapManagedVenv(dataDir) {
    const venvDir = path.join(dataDir, 'venv');
    const vpy = venvPythonPath(venvDir);
    const marker = path.join(venvDir, READY_MARKER);

    if (fs.existsSync(vpy) && fs.existsSync(marker) && canImportCore(vpy)) {
        return vpy;
    }

    const sysPy = probeSystemPython();
    if (!sysPy) {
        throw new Error(
            'Could not find Python >= 3.10. Install Python 3.11 or set `pythonPath` / `GEOLOC_PYTHON`.',
        );
    }

    fs.mkdirSync(dataDir, { recursive: true });
    if (!fs.existsSync(vpy)) {
        process.stderr.write(`[dsh-geoloc] bootstrapping managed venv (Python ${sysPy.version}) at ${venvDir}\n`);
        const mk = spawnSync(
            sysPy.cmd,
            [...sysPy.prefix, '-m', 'venv', venvDir],
            { stdio: ['ignore', 2, 2], windowsHide: true, timeout: 120_000 },
        );
        if (mk.status !== 0 || !fs.existsSync(vpy)) {
            throw new Error(`Failed to create venv at ${venvDir} (exit=${mk.status})`);
        }
    }

    if (!canImportCore(vpy)) {
        process.stderr.write(`[dsh-geoloc] installing core deps (${CORE_DEPS.join(', ')})...\n`);
        const pip = spawnSync(
            vpy,
            ['-m', 'pip', 'install', '--no-cache-dir', '--disable-pip-version-check', ...CORE_DEPS],
            { stdio: ['ignore', 2, 2], windowsHide: true, timeout: 300_000 },
        );
        if (pip.status !== 0) {
            throw new Error(`pip install failed (exit=${pip.status})`);
        }
    }

    fs.writeFileSync(marker, `${new Date().toISOString()}\n`, 'utf8');
    return vpy;
}

export function resolvePythonPath(configPython = '', dataDir = defaultDataDir(), pkgRoot = PKG_ROOT) {
    const explicit = String(configPython || '').trim();
    if (explicit && fs.existsSync(explicit)) return explicit;

    const envPy = (process.env.GEOLOC_PYTHON || '').trim();
    if (envPy && fs.existsSync(envPy)) return envPy;

    const managedPy = venvPythonPath(path.join(dataDir, 'venv'));
    if (fs.existsSync(managedPy) && canImportCore(managedPy)) return managedPy;

    const devVenvPy = venvPythonPath(path.resolve(pkgRoot, '../..', '.venv'));
    if (fs.existsSync(devVenvPy) && canImportCore(devVenvPy)) return devVenvPy;

    return bootstrapManagedVenv(dataDir);
}
