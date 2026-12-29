'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const queryPath = path.join(__dirname, '../../frontend/query');

function setupMount({ existingDataset = null, unavailable = false } = {}) {
  const answers = ['1', 'runs\\decode'];
  const sources = new Map();
  const deletedDatasets = [];
  const readiness = [];
  let mountedDataset = existingDataset;
  const context = vm.createContext({
    document: {
      readyState: 'loading',
      addEventListener() {},
      getElementById() { return null; }
    },
    setTimeout() { return 0; },
    PA: {
      query: {
        get: (id) => sources.get(id),
        register: (id, source) => sources.set(id, source),
        unregister: (id) => sources.delete(id)
      },
      agent: {
        setReady: (ready) => readiness.push(ready)
      },
      store: {
        async deleteDataset(id) { deletedDatasets.push(id); }
      },
      group: {
        activeId: () => 'g1',
        active: () => ({ members: { profiling: mountedDataset } }),
        activeName: () => '测试组',
        confirm: () => true,
        prompt: () => answers.shift(),
        bridgeMode: async () => 'bridge',
        listReferenceRoots: async () => [{ id: 'fixtures', name: '测试数据' }],
        async referenceSource(groupId, slot, rootId, relativePath, name) {
          assert.deepEqual([groupId, slot, rootId, relativePath], ['g1', 'profiling', 'fixtures', 'runs/decode']);
          mountedDataset = name;
          return { id: groupId, members: { profiling: name } };
        }
      }
    },
    async fetch(url) {
      assert.equal(url, '/local-api/groups/g1/profiling/state');
      if (unavailable) throw new Error('桥侧读取失败');
      const overview = { name: mountedDataset };
      return {
        ok: true,
        async json() {
          return { overview, source_version: 'v2', snapshot: { overview } };
        }
      };
    }
  });
  for (const script of ['profiling_bridge.js', 'host.js']) {
    vm.runInContext(fs.readFileSync(path.join(queryPath, script), 'utf8'), context, { filename: script });
  }
  return { host: context.PA.host, sources, deletedDatasets, readiness };
}

test('首次引用 Profiling 后，助手可立即查询桥侧概览', async () => {
  const { host, sources, readiness } = setupMount();
  const mounted = await host.mountProfiling();

  assert.equal(mounted?.members.profiling, 'decode');
  assert.equal(sources.get('profiling')?.get_overview()?.name, 'decode');
  assert.equal(readiness.at(-1), true);
});

test('在已有数据组中更换引用后，清理旧浏览器缓存并查询新目录', async () => {
  const { host, sources, deletedDatasets } = setupMount({ existingDataset: 'old-dataset' });
  const mounted = await host.mountProfiling();

  assert.equal(mounted?.members.profiling, 'decode');
  assert.deepEqual(deletedDatasets, ['old-dataset']);
  assert.equal(sources.get('profiling')?.get_overview()?.name, 'decode');
});

test('引用已登记但桥侧状态读取失败时，助手保持未就绪', async () => {
  const { host, sources, readiness } = setupMount({ unavailable: true });

  await host.mountProfiling();

  assert.equal(sources.get('profiling'), undefined);
  assert.equal(readiness.at(-1), false);
});
