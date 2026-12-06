import { apiGet, apiPost, clearEl, createEl, setText, showToast } from './api.js';

function applyChallengeScorePayload(d) {
  if (!d || !d.success) return;
  const lat = d.latest || {};
  const tot = lat.total_score !== undefined && lat.total_score !== null ? Number(lat.total_score).toLocaleString() : '--';
  const day = lat.daily_score !== undefined && lat.daily_score !== null ? Number(lat.daily_score).toLocaleString() : '--';
  const cap = lat.daily_cap !== undefined && lat.daily_cap !== null ? Number(lat.daily_cap).toLocaleString() : '2,000';
  setText('brainChallengeTotal', tot);
  setText('brainChallengeDaily', `${day} / ${cap}`);
  setText('brainChallengeRank', lat.rank_value !== undefined && lat.rank_value !== null ? `#${lat.rank_value}` : '--');
  setText('brainChallengeDays60', lat.submission_days_60d !== undefined && lat.submission_days_60d !== null ? `${lat.submission_days_60d} 天` : '--');
  setText('brainChallengeUniq', lat.uniqueness !== undefined && lat.uniqueness !== null ? `${(Number(lat.uniqueness) * 100).toFixed(1)}%` : '--');
  setText('brainChallengePct', `${d.progress_pct_to_10000 ?? 0}%`);
  setText('brainChallengeRemaining', Number(d.distance_to_10000 ?? 10000).toLocaleString());
  const bar = document.getElementById('brainChallengeProgressBar');
  if (bar) bar.style.width = `${Math.min(100, Number(d.progress_pct_to_10000 || 0))}%`;

  const eta = d.eta_to_10000 || {};
  setText(
    'brainChallengeEta',
    eta.ready ? `約 ${eta.estimated_days} 天 (${eta.optimistic_days}~${eta.conservative_days}天)` : `已觀測 ${eta.observations || 0}/7 日`
  );
  setText('brainChallengeObsAt', lat.observed_at || '尚未同步');
  setText('brainChallengeSource', lat.source || 'LOCAL_DB');
  setText('brainChallengeNextRefresh', d.next_official_refresh_taipei || '--');
}

export async function syncBrainChallengeScore(forceRefresh = false) {
  try {
    if (forceRefresh) {
      const postRes = await apiPost('/api/brain/challenge_score', {});
      if (!postRes.success) {
        showToast(`BRAIN 同步提示: ${postRes.error || postRes.status || 'OFFLINE'}`);
      } else {
        showToast('BRAIN Challenge 分數已更新');
      }
    }
    const d = await apiGet('/api/brain/challenge_score');
    applyChallengeScorePayload(d);
  } catch (err) {
    console.error('[BRAIN_SCORE]', err);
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

    const autoSubmitFrozen = d.auto_submit_enabled === false;
    const submitBtn = document.getElementById('btnSubmitNewAlpha');
    if (submitBtn) {
      submitBtn.disabled = autoSubmitFrozen;
      submitBtn.title = autoSubmitFrozen ? '自動提交已凍結 (BRAIN_AUTO_SUBMIT_ENABLED=false)' : '';
    }

    const list = document.getElementById('alphaList');
    if (!list) return;
    clearEl(list);
    if (autoSubmitFrozen) {
      list.appendChild(
        createEl('div', {
          attrs: { id: 'brainAutoSubmitFrozenBanner' },
          className: 'stat-card text-xs text-amber mb-2',
          text: '⚠️ BRAIN 自動提交已凍結 (BRAIN_AUTO_SUBMIT_ENABLED=false)，Submit 按鈕已鎖定。',
        })
      );
    }
    const rows = Array.isArray(d.alphas) ? d.alphas : [];
    if (rows.length === 0) {
      list.appendChild(createEl('div', { className: 'stat-card text-xs text-muted', text: '尚無已完成 BRAIN 官方模擬的 Alpha，背景 Worker 持續挖掘中。' }));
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
          text: autoSubmitFrozen ? 'Submit 已凍結' : '驗證並正式 Submit',
        });
        actionNode.disabled = autoSubmitFrozen;
        if (!autoSubmitFrozen) {
          actionNode.addEventListener('click', () => submitDirectAlpha(a.id, rawId));
        }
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
  } catch (err) {
    console.error('[BRAIN_ALPHAS]', err);
  }
}

export function initBrainPanel() {
  document.getElementById('btnSyncBrainScore')?.addEventListener('click', () => syncBrainChallengeScore(true));
  document.getElementById('btnReloadBlueprints')?.addEventListener('click', loadBrainBlueprintsAndLessons);
  document.getElementById('btnRefreshAlphas')?.addEventListener('click', fetchAlphas);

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
