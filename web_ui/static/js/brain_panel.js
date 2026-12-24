import { apiGet, apiPost, clearEl, createEl, setText, showToast } from './api.js';

let lastAlphaRows = [];

function applyWarRoomPayload(d) {
  if (!d || !d.success) return;
  const pyr = d.pyramid || {};
  const osm = d.osmosis || {};
  const ng = osm.next_goal || {};
  const pp = d.power_pool || {};
  const s2 = d.stage2_full_promote || {};
  const pool = d.ai_tuned_pool || {};

  const pct = Number(pyr.coverage_pct ?? 0);
  setText('brainChallengePct', `${pct.toFixed(1)}%`);
  setText('brainRegionCoverage', `${d.regions_unlocked_count ?? 10} / ${d.regions_total ?? 13} 區`);
  const bar = document.getElementById('brainChallengeProgressBar');
  if (bar) bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;

  setText('warRoomPyramid', `${pyr.filled ?? 0} / ${pyr.master_target ?? 31} (平台 ${pyr.platform_filled ?? 0}/${pyr.platform_total ?? 211})`);
  setText('warRoomPowerPool', `待送 ${pp.pending_count ?? 0} | 錄取 ${pp.accepted_total ?? 0} | 已交 ${pp.submitted_total ?? 0}`);
  const needA = Number(ng.need_alphas ?? 0);
  setText('warRoomOsmosis', `${osm.regions ?? 0} 區 (${osm.score_entries ?? 0} 筆) | 差 ${needA} 支`);
  setText('warRoomStage2', `排隊 ${s2.queued_pending ?? 0} | 晉級 ${s2.seeds_promoted ?? 0}`);
  const masterPart = Number(pool.master_total ?? 0) > 0 ? ` · 主池 ${Number(pool.master_total).toLocaleString()}` : '';
  setText('warRoomAiPoolDepth', `${Number(pool.pending_estimate ?? 0).toLocaleString()} / ${pool.batch_files ?? 0} 檔${masterPart}`);
  setText('warRoomAiPoolRate', `${Number(pool.drain_per_hour ?? 0).toFixed(1)} / hr (1h:${pool.dispatched_1h ?? 0})`);

  const missing = Array.isArray(pyr.missing_targets) && pyr.missing_targets.length > 0
    ? pyr.missing_targets.slice(0, 6).join(', ')
    : (Array.isArray(ng.gaps) && ng.gaps.length > 0 ? ng.gaps.slice(0, 4).join(', ') : '無');
  setText('warRoomMissingTargets', missing);
  const obsBase = d.updated_at_taipei || '尚未同步';
  const staleMin = Math.round(Number(d.telemetry_age_min ?? 0));
  const obsText = d.miner_stale ? `${obsBase} (⚠️ 礦工停滯 ${staleMin} 分鐘)` : obsBase;
  setText('brainChallengeObsAt', obsText);
  const obsEl = document.getElementById('brainChallengeObsAt');
  if (obsEl) {
    obsEl.classList.toggle('text-amber', Boolean(d.miner_stale));
  }
}

export async function loadBrainForensics() {
  try {
    const d = await apiGet('/api/brain/forensics');
    if (!d || !d.success) return;
    const f = d.funnel_24h || {};
    setText('funnelMined', `${f.mined ?? 0}`);
    setText('funnelCompleted', `${f.completed ?? 0} (${f.complete_rate_pct ?? 0}%)`);
    setText('funnelNearMiss', `${f.near_miss ?? 0} (${f.near_miss_rate_pct ?? 0}%)`);
    setText('funnelStage2', `${f.stage2_promoted ?? 0}`);
    setText('funnelAccepted', `${f.accepted ?? 0} (${f.accept_rate_pct ?? 0}%)`);
    setText('funnelSubmitted', `${f.submitted ?? 0}`);
    const sur = d.surrogate_model || {};
    const cfb = d.continuous_feedback || {};
    const srm = d.srm_health || {};
    const surParts = [`${sur.size_kb ?? 0}KB`];
    if (sur.recommended_corr_threshold !== null && sur.recommended_corr_threshold !== undefined) {
      surParts.push(`thr=${Number(sur.recommended_corr_threshold).toFixed(2)}`);
    }
    if (cfb.pass_auc !== null && cfb.pass_auc !== undefined) {
      surParts.push(`passAUC=${Number(cfb.pass_auc).toFixed(3)}`);
    }
    if (sur.corr_auc !== null && sur.corr_auc !== undefined) {
      surParts.push(`corrAUC=${Number(sur.corr_auc).toFixed(3)}`);
    }
    if (cfb.val_corr_recall !== null && cfb.val_corr_recall !== undefined) {
      surParts.push(`rec=${Number(cfb.val_corr_recall).toFixed(2)}`);
    }
    if (cfb.corr_ece !== null && cfb.corr_ece !== undefined) {
      surParts.push(`ECE=${Number(cfb.corr_ece).toFixed(3)}`);
    }
    const surTag = sur.active ? `Surrogate: ON (${surParts.join(' · ')})` : 'Surrogate: OFF';
    const evqTag = `EVQ=${srm.ev_queue_pending ?? 0} (${Number(srm.ev_queue_drain_per_hour ?? 0).toFixed(1)}/hr) · SuperAlpha=${srm.superalpha_ready_count ?? 0}群/${srm.superalpha_baskets_count ?? 0}籃 · CB_open=${srm.circuit_breaker_open_count ?? 0}`;
    const cooledRd = Array.isArray(cfb.cooled_down_region_delays) && cfb.cooled_down_region_delays.length > 0
      ? cfb.cooled_down_region_delays
      : (Array.isArray(cfb.cooled_down_regions) ? cfb.cooled_down_regions : []);
    const d0Ex = cfb.usa_d0_exempt_from_cooldown ? ' (D0豁免)' : '';
    const coolTag = cooledRd.length > 0 ? ` · 冷卻: ${cooledRd.slice(0, 4).join(',')}${d0Ex}` : '';
    const ws = cfb.whitespace_discovery && typeof cfb.whitespace_discovery === 'object' ? cfb.whitespace_discovery : {};
    let wsTag = '';
    if (ws.skipped && String(ws.reason || '') === 'EVQ_SUFFICIENT') {
      wsTag = ` · 空白EVQ充足(${Number(ws.evq_pending_before ?? 0)}筆)`;
    } else if (ws.enqueued !== null && ws.enqueued !== undefined) {
      wsTag = ` · 空白補血 ${Number(ws.enqueued)}筆`;
    }
    const zeroAlert = d.daily_accepted_zero_alert ? ' · ⚠️ 今日錄取為 0' : '';
    setText('brainForensicsMeta', `Pyramid ${d.pyramid_filled ?? 0}/${d.pyramid_total ?? 31} · ${surTag} · ${evqTag}${coolTag}${wsTag}${zeroAlert} · ${d.updated_at_taipei || ''}`);

    const matBox = document.getElementById('brainPyramidMatrix');
    if (matBox) {
      clearEl(matBox);
      (d.pyramid_matrix || []).forEach((c) => {
        const cls = c.filled ? 'guardrail-chip is-safe' : (Number(c.have || 0) > 0 ? 'guardrail-chip is-gold' : 'guardrail-chip');
        matBox.appendChild(createEl('span', { className: cls, text: `${c.region} D${c.delay} ${c.category} ${c.have}/${c.target}` }));
      });
    }

    const fcBox = document.getElementById('brainFailureCodes');
    if (fcBox) {
      clearEl(fcBox);
      const entries = Object.entries(d.failure_codes_7d || {});
      if (entries.length === 0) {
        fcBox.appendChild(createEl('div', { className: 'text-muted', text: '暫無失敗統計。' }));
      } else {
        entries.forEach(([k, v]) => {
          fcBox.appendChild(createEl('div', { className: 'row-between', text: `${k}: ${v}` }));
        });
      }
    }

    const dsBox = document.getElementById('brainDatasetHeatmap');
    if (dsBox) {
      clearEl(dsBox);
      const rows = Array.isArray(d.dataset_heatmap_7d) ? d.dataset_heatmap_7d : [];
      if (rows.length === 0) {
        dsBox.appendChild(createEl('div', { className: 'text-muted', text: '暫無資料集紀錄。' }));
      } else {
        rows.forEach((r) => {
          const cls = r.passed > 0 ? 'text-emerald' : (r.near_miss > 0 ? 'text-amber' : 'text-muted');
          dsBox.appendChild(createEl('div', {
            className: cls,
            text: `${r.region} ${r.dataset_id} | N=${r.total} P=${r.passed} NM=${r.near_miss} (${r.pass_rate_pct}%) maxSh=${r.max_sharpe}`,
          }));
        });
      }
    }
  } catch (err) {
    console.error('[BRAIN_FORENSICS]', err);
  }
}

export async function loadBrainWarRoom() {
  try {
    const d = await apiGet('/api/brain/war_room');
    applyWarRoomPayload(d);
    loadBrainForensics();
  } catch (err) {
    console.error('[BRAIN_WAR_ROOM]', err);
  }
}

export async function runKbSearch() {
  const q = String(document.getElementById('kbSearchInput')?.value || '').trim();
  const kb = String(document.getElementById('kbNamespaceSelect')?.value || 'all').trim();
  const resBox = document.getElementById('kbSearchResults');
  if (!resBox) return;
  if (!q) {
    setText('kbSearchMeta', '請輸入搜尋關鍵字');
    clearEl(resBox);
    resBox.appendChild(createEl('div', { className: 'text-muted', text: '請先輸入關鍵字（例如: funding, vector_neut, pyramid）。' }));
    return;
  }
  setText('kbSearchMeta', '搜尋中...');
  try {
    const d = await apiGet(`/api/kb/search?q=${encodeURIComponent(q)}&kb=${encodeURIComponent(kb)}&top=10`);
    clearEl(resBox);
    if (!d.success) {
      setText('kbSearchMeta', `搜尋失敗: ${d.error || 'UNKNOWN'}`);
      return;
    }
    const rows = Array.isArray(d.results) ? d.results : [];
    setText('kbSearchMeta', `索引總數 ${Number(d.total_docs || 0).toLocaleString()} | 命中 ${rows.length} 筆 (${d.kb || kb})`);
    if (rows.length === 0) {
      resBox.appendChild(createEl('div', { className: 'text-muted', text: '查無符合結果。' }));
      return;
    }
    rows.forEach((r) => {
      const children = [
        createEl('div', { className: 'row-between' }, [
          createEl('span', { className: 'badge badge-sky', text: `${r.source_kb || 'kb'} · ${r.section_key || ''}` }),
          createEl('span', { className: 'text-muted mono', text: `score=${r.score ?? 0}` }),
        ]),
        createEl('div', { className: 'text-amber mt-1', text: r.title || '(untitled)' }),
      ];
      if (r.formula) {
        children.push(createEl('div', { className: 'mono text-emerald mt-1', text: r.formula }));
      }
      if (r.body) {
        children.push(createEl('div', { className: 'text-muted mt-1', text: r.body }));
      }
      resBox.appendChild(createEl('div', { className: 'stat-card mb-2' }, children));
    });
  } catch (err) {
    setText('kbSearchMeta', `搜尋錯誤: ${err.message}`);
  }
}

export async function syncBrainChallengeScore(forceRefresh = false) {
  await loadBrainWarRoom();
  if (forceRefresh) {
    showToast('Gold Consultant 戰情室已更新');
  }
}

export async function loadBrainBlueprintsAndLessons() {
  try {
    const [bpData, lsData] = await Promise.all([
      apiGet('/api/brain/blueprints'),
      apiGet('/api/brain/research/lessons'),
    ]);
    const box = document.getElementById('brainBlueprintsContainer');
    if (box && bpData.success && Array.isArray(bpData.blueprints)) {
      clearEl(box);
      bpData.blueprints.forEach((b) => {
        const inner = b.blueprint || {};
        const fails = (inner.expected_failure_modes || []).join(', ') || 'NONE';
        box.appendChild(
          createEl('div', { className: 'stat-card' }, [
            createEl('div', { className: 'row-between' }, [
              createEl('span', { className: 'badge', text: `${b.blueprint_id} (${b.family})` }),
              createEl('span', { className: 'text-xs mono text-muted', text: `SHA:${String(b.blueprint_hash || '').slice(0, 8)}` }),
            ]),
            createEl('div', { className: 'text-sm mt-1', text: b.title || '' }),
            createEl('div', { className: 'text-xs text-muted mt-1', text: `經濟假說: ${b.rationale || ''}` }),
            createEl('div', { className: 'text-xs text-emerald mt-1', text: `可證偽主張: ${b.falsifiable_claim || ''}` }),
            createEl('div', { className: 'text-xs text-amber mono mt-1', text: `預期失效模式: ${fails}` }),
            createEl('div', { className: 'text-xs mono text-muted mt-1', text: inner.expression_template || '' }),
          ])
        );
      });
    }

    const lBox = document.getElementById('brainResearchLessonsBox');
    if (lBox && lsData.success && Array.isArray(lsData.lessons) && lsData.lessons.length > 0) {
      clearEl(lBox);
      lsData.lessons.forEach((l) => {
        lBox.appendChild(
          createEl('div', {
            className: 'text-xs mono',
            text: `[${l.family} / ${l.data_domain}] Gate: ${l.failure_gate} | 有效修正: ${l.effective_fix || 'N/A'} | 已攔截: ${(l.ineffective_fixes || []).join(', ')}`,
          })
        );
      });
    }
  } catch (err) {
    console.error('[BRAIN_BLUEPRINTS]', err);
  }
}

async function submitDirectAlpha(vaultId, brainAlphaId) {
  try {
    const d = await apiPost('/api/brain/submit_direct', {
      vault_id: vaultId,
      brain_alpha_id: brainAlphaId,
    });
    showToast(d.message || (d.success ? '已正式送出' : '送出未完成'));
    await fetchAlphas();
  } catch (err) {
    showToast(`直接送出失敗 (${err.status || 'ERR'}): ${err.message}`);
  }
}

async function testAlpha(vaultId, expression) {
  try {
    const job = await apiPost('/api/brain/simulations', {
      expression,
      vault_id: vaultId,
      auto_submit: false,
    });
    const jobId = job.job_id;
    const nextPoll = (job.next_poll_seconds || 2.0) * 1000;
    showToast(`Alpha 已排入送測佇列 (Job: ${jobId})`);

    let attempts = 0;
    const timer = window.setInterval(async () => {
      attempts += 1;
      if (attempts > 60) {
        window.clearInterval(timer);
        showToast(`Job ${jobId} 輪詢逾時，請稍後刷新查看`);
        return;
      }
      try {
        const resData = await apiGet(`/api/brain/jobs/${encodeURIComponent(jobId)}`);
        const j = resData.job || resData;
        const st = j.status;
        if (st === 'COMPLETED') {
          window.clearInterval(timer);
          showToast(`BRAIN 模擬完成: Alpha ${j.alpha_id || j.simulation_id || jobId}`);
          fetchAlphas();
        } else if (st === 'FAILED' || st === 'AUTH_FAILED' || st === 'TIMEOUT' || st === 'OFFLINE') {
          window.clearInterval(timer);
          showToast(`模擬中止 [${st}]: ${j.safe_error || j.error || ''}`);
          fetchAlphas();
        }
      } catch (_) {}
    }, nextPoll);
  } catch (err) {
    showToast(`送測失敗: ${err.message}`);
  }
}

export async function fetchAlphas() {
  syncBrainChallengeScore(false);
  loadBrainBlueprintsAndLessons();
  try {
    const d = await apiGet('/api/brain/alphas/discovered');
    if (!d.success) return;
    const s = d.stats || {};
    setText('brainTotalAlphas', `${Number(d.count ?? 0)} 組`);
    setText('brainAvgSharpe', Number(s.avg_sharpe || 0).toFixed(2));
    setText('brainAvgFitness', Number(s.avg_fitness || 0).toFixed(2));
    setText('brainAvgTurnover', `${Number(s.avg_turnover_pct || 0).toFixed(2)}%`);

    lastAlphaRows = Array.isArray(d.alphas) ? d.alphas : [];
    renderFilteredAlphas();
  } catch (err) {
    console.error('[BRAIN_ALPHAS]', err);
  }
}

function renderFilteredAlphas() {
  const list = document.getElementById('alphaList');
  if (!list) return;
  clearEl(list);
  const q = String(document.getElementById('alphaFilterInput')?.value || '').trim().toLowerCase();
  const statusMode = String(document.getElementById('alphaStatusFilter')?.value || 'ALL').toUpperCase();
  const rows = lastAlphaRows.filter((a) => {
    const st = String(a.status || '').toUpperCase();
    const isReady = st === 'BRAIN_COMPLETE' || st === 'SUBMISSION_CANDIDATE' || st === 'IS_CHECK_PASSED';
    if (statusMode === 'READY' && !isReady) return false;
    if (statusMode === 'SUBMITTED' && st !== 'SUBMITTED') return false;
    if (statusMode === 'OTHER' && (isReady || st === 'SUBMITTED')) return false;
    if (!q) return true;
    const hay = `${a.brain_alpha_id || ''} ${a.name || ''} ${a.expression || ''} ${a.status || ''}`.toLowerCase();
    return hay.includes(q);
  });
  if (rows.length === 0) {
    const emptyMsg = lastAlphaRows.length === 0
      ? '尚無已完成 BRAIN 官方模擬的 Alpha，背景 Worker 持續挖掘中。'
      : '沒有符合目前篩選條件的 Alpha。';
    list.appendChild(createEl('div', { className: 'stat-card text-xs text-muted', text: emptyMsg }));
    return;
  }

  rows.forEach((a) => {
      const marginText = a.margin === null || a.margin === undefined ? 'UNAVAILABLE' : `${(Number(a.margin) * 10000).toFixed(2)} bps`;
      const isChk = a.is_check_status || 'UNAVAILABLE';
      const selfCorr = a.self_correlation === null || a.self_correlation === undefined ? 'UNAVAILABLE' : Number(a.self_correlation).toFixed(3);
      const alphaIdLabel = a.brain_alpha_id || a.name;
      const st = String(a.status || '').toUpperCase();
      const rawId = String(a.brain_alpha_id || a.name || '').replace(/^BRAIN_/, '');

      let actionNode = null;
      if (st === 'BRAIN_COMPLETE' || st === 'SUBMISSION_CANDIDATE' || st === 'IS_CHECK_PASSED') {
        actionNode = createEl('button', {
          type: 'button',
          className: 'btn btn-emerald btn-sm',
          text: '驗證並正式 Submit',
        });
        actionNode.addEventListener('click', () => submitDirectAlpha(a.id, rawId));
      } else if (st === 'SUBMITTED') {
        actionNode = createEl('span', { className: 'badge badge-emerald', text: '已正式提交' });
      } else {
        actionNode = createEl('button', {
          type: 'button',
          className: 'btn btn-primary btn-sm',
          text: '送往 BRAIN 模擬',
        });
        actionNode.addEventListener('click', () => testAlpha(a.id, a.expression || ''));
      }

      const card = createEl('div', { className: 'stat-card mb-2' }, [
        createEl('div', { className: 'row-between' }, [
          createEl('span', { className: 'text-amber mono text-xs', text: alphaIdLabel }),
          createEl('span', { className: 'badge badge-emerald', text: a.status }),
        ]),
        createEl('div', { className: 'text-xs mono text-muted mt-1', text: a.expression }),
        createEl('div', {
          className: 'text-xs text-muted mt-1',
          text: `Sharpe: ${a.sharpe} | Fitness: ${a.fitness} | Turnover: ${(Number(a.turnover) * 100).toFixed(2)}% | Margin: ${marginText} | IS: ${isChk} | Corr: ${selfCorr}`,
        }),
        createEl('div', { className: 'mt-2' }, [actionNode]),
      ]);
      list.appendChild(card);
    });
}

export function initBrainPanel() {
  document.getElementById('btnSyncBrainScore')?.addEventListener('click', () => syncBrainChallengeScore(true));
  document.getElementById('btnReloadBlueprints')?.addEventListener('click', loadBrainBlueprintsAndLessons);
  document.getElementById('btnRefreshAlphas')?.addEventListener('click', fetchAlphas);
  document.getElementById('alphaFilterInput')?.addEventListener('input', renderFilteredAlphas);
  document.getElementById('alphaStatusFilter')?.addEventListener('change', renderFilteredAlphas);
  document.getElementById('btnKbSearch')?.addEventListener('click', runKbSearch);
  document.getElementById('kbSearchInput')?.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') runKbSearch();
  });

  document.getElementById('btnSubmitNewAlpha')?.addEventListener('click', async () => {
    try {
      const d = await apiPost('/api/brain/submit_alpha', {
        name: document.getElementById('alphaName')?.value || 'Custom_Alpha',
        brain_alpha_id: (document.getElementById('alphaBrainId')?.value || '').trim(),
        expression: document.getElementById('alphaExpr')?.value || '',
        sharpe: parseFloat(document.getElementById('alphaSharpe')?.value || '1.45'),
        fitness: parseFloat(document.getElementById('alphaFitness')?.value || '1.30'),
        turnover: parseFloat(document.getElementById('alphaTurnover')?.value || '32'),
      });
      showToast(d.message || '已處理');
      if (d.success) fetchAlphas();
    } catch (err) {
      showToast(`提交被拒絕 (${err.status || 'ERR'}): ${err.message}`);
    }
  });
}
