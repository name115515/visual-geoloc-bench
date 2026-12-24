/**
 * Standalone DSH plugin smoke test: validates manifest, embedded python core,
 * cordis.patch.yml, runtime resolution, and live MCP stdio bridge round-trip.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PythonMcpBridge } from '../lib/bridge.js';
import { resolveLocatorRoot } from '../lib/runtime.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(__dirname, '..');
const locatorRoot = path.resolve(pkgRoot, '../..');

// 1. Validate DSH bundle manifest, embedded core, and patch file
const pkg = JSON.parse(fs.readFileSync(path.join(pkgRoot, 'package.json'), 'utf8'));
assert.equal(pkg.name, 'dsh-geoloc');
assert.equal(pkg.version, '0.3.0');
assert.equal(pkg.type, 'module');
assert.equal(pkg.dsh?.bundle?.patch, './cordis.patch.yml');
assert.ok(pkg.files.includes('python'), 'package.json files must include embedded python core');

const resolvedRoot = resolveLocatorRoot('', pkgRoot);
assert.equal(
    path.resolve(resolvedRoot),
    path.join(pkgRoot, 'python'),
    'resolveLocatorRoot should default to embedded ./python core',
);
assert.ok(fs.existsSync(path.join(resolvedRoot, 'geoloc_tool', 'mcp_server.py')));

const patchText = fs.readFileSync(path.join(pkgRoot, 'cordis.patch.yml'), 'utf8');
assert.match(patchText, /id:\s*geoloc/);
assert.match(patchText, /name:\s*dsh-geoloc/);
console.log('[OK] standalone manifest, embedded python core & cordis.patch.yml validated');

// 2. Test live PythonMcpBridge with zero explicit paths
const bridge = new PythonMcpBridge({ defaultTimeoutMs: 30_000 });
try {
    const status = await bridge.callTool('geoloc_runtime_status', {});
    assert.equal(status.version, '0.3.0');
    assert.deepEqual(status.modes, ['auto', 'local', 'vlm', 'hybrid']);
    console.log('[OK] geoloc_runtime_status:', JSON.stringify({
        version: status.version,
        geoclip_available: status.geoclip_available,
        ocr_available: status.ocr_available,
        modes: status.modes,
    }));

    const sampleImg = path.join(locatorRoot, 'dataset', 'images', 'img_030.jpg');
    const info = await bridge.callTool('geoloc_exif_inspect', { image_path: sampleImg });
    assert.equal(typeof info.has_exif, 'boolean');
    assert.equal(typeof info.has_gps, 'boolean');
    assert.equal(info.has_gps, false);
    console.log('[OK] geoloc_exif_inspect:', JSON.stringify(info));

    // Error handling must surface cleanly without killing the server
    await assert.rejects(
        () => bridge.callTool('geoloc_exif_inspect', { image_path: 'does_not_exist_123.jpg' }),
        /找不到图片文件/,
    );
    console.log('[OK] PythonMcpBridge error handling verified');

    const info2 = await bridge.callTool('geoloc_exif_inspect', { image_path: sampleImg });
    assert.equal(info2.has_gps, false);
    console.log('[OK] persistent MCP server survived error cleanly');
} finally {
    bridge.close();
}

console.log('ALL DSH PLUGIN SMOKE TESTS PASSED');
