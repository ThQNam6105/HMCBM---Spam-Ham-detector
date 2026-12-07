/* =============================================================
   PHÂN TÍCH NÂNG CAO — detailed metrics & charts per model
   - Part A: the emails just analysed (predictions, P(spam), timing, explanations,
             metrics against the actual labels the user confirms)
   - Part B: the official test set (1,235 emails) from /api/model-report
   Charts: Chart.js (loaded from CDN in index.html).
============================================================= */
(() => {
    'use strict';

    const MODELS = ['naive_bayes', 'knn', 'decision_tree'];
    const NAMES = { naive_bayes: 'Naive Bayes', knn: 'KNN', decision_tree: 'Decision Tree' };
    const FULL_NAMES = { naive_bayes: 'Multinomial Naive Bayes', knn: 'K-Nearest Neighbors', decision_tree: 'Decision Tree (cải tiến)' };
    const COLORS = { naive_bayes: '#2563eb', knn: '#f59e0b', decision_tree: '#8b5cf6' };
    const SPAM = '#dc2626', HAM = '#16a34a', GRID = '#e2e8f0';

    const state = { results: [], models: [], truth: {}, tab: null, report: null, reportError: null, charts: [], explainIndex: 0 };

    // ---------------------------------------------------------------- helpers
    const $ = (id) => document.getElementById(id);
    const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const pct = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d)}%`);
    const num = (v, d = 4) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
    const int = (v) => (v == null ? '—' : Number(v).toLocaleString('en-US'));
    const chartsAvailable = () => typeof window.Chart !== 'undefined';
    const valid = () => state.results.filter((r) => !r.error);
    const truthFromName = (name) => (/^spam/i.test(name) ? 'spam' : (/^ham/i.test(name) ? 'ham' : ''));

    function destroyCharts() {
        state.charts.forEach((c) => c.destroy());
        state.charts = [];
    }

    // white background so exported PNGs are not transparent + threshold line
    const plugins = [{
        id: 'whiteBg',
        beforeDraw(chart) {
            const { ctx, width, height } = chart;
            ctx.save();
            ctx.globalCompositeOperation = 'destination-over';
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, width, height);
            ctx.restore();
        },
    }, {
        id: 'threshold',
        afterDatasetsDraw(chart, _args, opts) {
            if (opts == null || opts.value == null) return;
            const axis = chart.scales[opts.axis || 'x'];
            if (!axis) return;
            const { ctx, chartArea } = chart;
            const pos = axis.getPixelForValue(opts.value);
            ctx.save();
            ctx.strokeStyle = opts.color || '#475569';
            ctx.setLineDash([5, 4]);
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            if ((opts.axis || 'x') === 'x') { ctx.moveTo(pos, chartArea.top); ctx.lineTo(pos, chartArea.bottom); }
            else { ctx.moveTo(chartArea.left, pos); ctx.lineTo(chartArea.right, pos); }
            ctx.stroke();
            ctx.fillStyle = opts.color || '#475569';
            ctx.font = '11px Inter, sans-serif';
            if ((opts.axis || 'x') === 'x') ctx.fillText(opts.label || '', pos + 4, chartArea.top + 12);
            else ctx.fillText(opts.label || '', chartArea.left + 4, pos - 4);
            ctx.restore();
        },
    }];

    function chartCard(id, title, note = '', tall = false) {
        return `<div class="adv-chart-card${tall ? ' tall' : ''}">
            <div class="adv-chart-head">
                <div><b>${esc(title)}</b>${note ? `<div class="adv-note">${note}</div>` : ''}</div>
                <button class="btn-text adv-png" data-chart="${id}" title="Tải biểu đồ dạng PNG"><i class="fa-solid fa-download"></i> PNG</button>
            </div>
            <div class="adv-canvas-wrap"><canvas id="${id}"></canvas></div>
        </div>`;
    }

    function makeChart(id, config) {
        const el = $(id);
        if (!el) return;
        if (!chartsAvailable()) {
            el.parentElement.innerHTML = '<div class="adv-empty">Không tải được thư viện biểu đồ (Chart.js cần kết nối Internet).</div>';
            return;
        }
        config.options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: { duration: 300 } }, config.options || {});
        config.options.plugins = Object.assign({ legend: { labels: { boxWidth: 12, font: { size: 11 } } } }, config.options.plugins || {});
        config.plugins = plugins;
        const chart = new window.Chart(el, config);
        chart.$advId = id;
        state.charts.push(chart);
    }

    function kpis(items) {
        return `<div class="adv-kpis">${items.map((k) => `
            <div class="adv-kpi ${k.cls || ''}" title="${esc(k.hint || '')}">
                <span class="adv-kpi-value">${k.value}</span>
                <span class="adv-kpi-label">${k.label}</span>
            </div>`).join('')}</div>`;
    }

    function confusionHTML(cm, caption) {
        const total = cm.tn + cm.fp + cm.fn + cm.tp;
        const cell = (v, rowTotal, good) => {
            const share = rowTotal ? v / rowTotal : 0;
            const color = good ? `rgba(22,163,74,${0.12 + share * 0.6})` : `rgba(220,38,38,${0.08 + share * 0.6})`;
            return `<td style="background:${color}"><b>${int(v)}</b><small>${pct(share, 1)}</small></td>`;
        };
        return `<div class="adv-cm">
            <div class="adv-cm-title">${caption} <span class="adv-note">(${int(total)} email; % theo hàng)</span></div>
            <table>
                <tr><th></th><th>Dự đoán HAM</th><th>Dự đoán SPAM</th></tr>
                <tr><th>Thực tế HAM</th>${cell(cm.tn, cm.tn + cm.fp, true)}${cell(cm.fp, cm.tn + cm.fp, false)}</tr>
                <tr><th>Thực tế SPAM</th>${cell(cm.fn, cm.fn + cm.tp, false)}${cell(cm.tp, cm.fn + cm.tp, true)}</tr>
            </table>
            <div class="adv-note">TN = ${cm.tn} • FP = ${cm.fp} (ham bị chặn nhầm) • FN = ${cm.fn} (spam lọt lưới) • TP = ${cm.tp}</div>
        </div>`;
    }

    function computeMetrics(pairs) {
        // pairs: [{actual:'spam'|'ham', predicted:'spam'|'ham'}]
        const cm = { tn: 0, fp: 0, fn: 0, tp: 0 };
        pairs.forEach(({ actual, predicted }) => {
            if (actual === 'spam') { predicted === 'spam' ? cm.tp++ : cm.fn++; }
            else { predicted === 'spam' ? cm.fp++ : cm.tn++; }
        });
        const div = (a, b) => (b ? a / b : null);
        const precision = div(cm.tp, cm.tp + cm.fp);
        const recall = div(cm.tp, cm.tp + cm.fn);
        return {
            n: pairs.length, cm,
            accuracy: div(cm.tp + cm.tn, pairs.length),
            precision, recall,
            f1: precision != null && recall != null && precision + recall > 0 ? 2 * precision * recall / (precision + recall) : null,
            specificity: div(cm.tn, cm.tn + cm.fp),
        };
    }

    function batchMetrics(key) {
        const pairs = valid()
            .filter((r) => state.truth[r.filename] && r.predictions && r.predictions[key])
            .map((r) => ({ actual: state.truth[r.filename], predicted: r.predictions[key].label }));
        return pairs.length ? computeMetrics(pairs) : null;
    }

    // ---------------------------------------------------------------- public entry
    async function render(results, modelKeys) {
        state.results = results || [];
        state.models = MODELS.filter((m) => (modelKeys || []).includes(m));
        state.truth = {};
        valid().forEach((r) => { state.truth[r.filename] = truthFromName(r.filename); });
        state.explainIndex = 0;
        if (!state.tab || (state.tab !== 'compare' && !state.models.includes(state.tab))) state.tab = state.models[0];

        $('advancedSection').style.display = state.models.length ? 'block' : 'none';
        if (!state.models.length) return;
        renderTruth();
        renderTabs();
        if (!state.report && !state.reportError) {
            try {
                const res = await fetch('/api/model-report');
                const data = await res.json();
                if (data.success) state.report = data.report; else state.reportError = data.error;
            } catch (err) {
                state.reportError = 'Không tải được báo cáo mô hình.';
            }
        }
        renderPanel();
    }

    // ---------------------------------------------------------------- ground truth
    function renderTruth() {
        const rows = valid().map((r, i) => `
            <tr><td>${i + 1}</td><td><b>${esc(r.filename)}</b></td><td class="adv-subject">${esc(r.subject)}</td>
                <td><select data-file="${esc(r.filename)}" class="adv-truth-select">
                    <option value="" ${!state.truth[r.filename] ? 'selected' : ''}>Không rõ</option>
                    <option value="ham" ${state.truth[r.filename] === 'ham' ? 'selected' : ''}>HAM</option>
                    <option value="spam" ${state.truth[r.filename] === 'spam' ? 'selected' : ''}>SPAM</option>
                </select></td></tr>`).join('');
        const known = valid().filter((r) => state.truth[r.filename]).length;
        $('advTruth').innerHTML = `
            <summary><i class="fa-solid fa-tags"></i> Nhãn thực tế của email (${known}/${valid().length} đã có nhãn)
                <span class="adv-note">— tự nhận từ tên file bắt đầu bằng <code>ham</code>/<code>spam</code>, có thể chỉnh lại; dùng để tính Accuracy, Precision, Recall, F1.</span></summary>
            <div class="table-responsive"><table class="adv-table"><thead><tr><th>#</th><th>Tên file</th><th>Tiêu đề</th><th>Nhãn thực tế</th></tr></thead><tbody>${rows}</tbody></table></div>`;
        $('advTruth').querySelectorAll('.adv-truth-select').forEach((s) => s.addEventListener('change', () => {
            state.truth[s.dataset.file] = s.value;
            const open = $('advTruth').open;
            renderTruth();
            $('advTruth').open = open;
            renderPanel();
        }));
    }

    // ---------------------------------------------------------------- tabs
    function renderTabs() {
        const tabs = [...state.models.map((m) => ({ id: m, label: NAMES[m], color: COLORS[m] }))];
        if (state.models.length > 1) tabs.push({ id: 'compare', label: 'So sánh mô hình', color: '#0f172a' });
        $('advTabs').innerHTML = tabs.map((t) => `
            <button class="adv-tab ${state.tab === t.id ? 'active' : ''}" data-tab="${t.id}" style="--tab-color:${t.color}">
                <span class="adv-dot" style="background:${t.color}"></span>${esc(t.label)}</button>`).join('');
        $('advTabs').querySelectorAll('.adv-tab').forEach((b) => b.addEventListener('click', () => {
            state.tab = b.dataset.tab;
            state.explainIndex = 0;
            renderTabs();
            renderPanel();
        }));
    }

    function renderPanel() {
        destroyCharts();
        const panel = $('advPanel');
        panel.innerHTML = state.tab === 'compare' ? compareHTML() : modelHTML(state.tab);
        if (state.tab === 'compare') drawCompare(); else drawModel(state.tab);
        panel.querySelectorAll('.adv-png').forEach((b) => b.addEventListener('click', () => downloadChart(b.dataset.chart)));
        const sel = $('advExplainSelect');
        if (sel) sel.addEventListener('change', () => { state.explainIndex = Number(sel.value); renderPanel(); });
    }

    function downloadChart(id) {
        const chart = state.charts.find((c) => c.$advId === id);
        if (!chart) return;
        const a = document.createElement('a');
        a.href = chart.toBase64Image('image/png', 1);
        a.download = `${id}.png`;
        a.click();
    }

    // =========================================================== MODEL TAB
    function modelHTML(key) {
        const rows = valid().filter((r) => r.predictions && r.predictions[key]);
        const preds = rows.map((r) => r.predictions[key]);
        const spam = preds.filter((p) => p.label === 'spam').length;
        const avg = (arr) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null);
        const m = batchMetrics(key);
        const rep = state.report && state.report.models[key];

        let html = `<div class="adv-model-head" style="border-color:${COLORS[key]}">
            <h3>${esc(FULL_NAMES[key])}</h3>
            <span class="adv-note">${rep ? esc(rep.algorithm) : ''}</span></div>`;

        // ---------------- Part A: current batch
        html += `<h4 class="adv-section"><i class="fa-solid fa-envelope-open-text"></i> A. Kết quả trên ${rows.length} email vừa phân tích</h4>`;
        html += kpis([
            { label: 'Email được phân tích', value: int(rows.length) },
            { label: 'Dự đoán SPAM', value: int(spam), cls: 'spam' },
            { label: 'Dự đoán HAM', value: int(rows.length - spam), cls: 'ham' },
            { label: 'P(spam) trung bình', value: pct(avg(preds.map((p) => p.prob_spam ?? 0))) },
            { label: 'Độ tin cậy trung bình', value: pct(avg(preds.map((p) => p.probability ?? 0))), hint: 'Xác suất của nhãn được dự đoán' },
            { label: 'Thời gian dự đoán TB', value: `${num(avg(preds.map((p) => p.inference_ms)), 2)} ms`, hint: 'Gồm predict + predict_proba cho 1 email' },
        ]);
        if (m) {
            html += `<div class="adv-grid-2">
                <div>${kpis([
                    { label: 'Accuracy', value: pct(m.accuracy) },
                    { label: 'Precision (spam)', value: pct(m.precision) },
                    { label: 'Recall (spam)', value: pct(m.recall) },
                    { label: 'F1-score', value: pct(m.f1) },
                    { label: 'Specificity (ham)', value: pct(m.specificity) },
                    { label: 'Email có nhãn', value: `${m.n}/${rows.length}` },
                ])}</div>
                <div>${confusionHTML(m.cm, 'Confusion matrix trên các email vừa phân tích')}</div></div>`;
        } else {
            html += '<p class="adv-note adv-hint">Chưa có nhãn thực tế nào → chỉ hiển thị dự đoán. Chọn nhãn ở bảng "Nhãn thực tế" phía trên để tính Accuracy, Precision, Recall, F1.</p>';
        }
        html += `<div class="adv-charts">
            ${chartCard('advBatchProb', 'Xác suất SPAM của từng email', 'Ngưỡng quyết định 0.5 — cột đỏ: dự đoán SPAM, xanh: dự đoán HAM', rows.length > 8)}
            ${chartCard('advBatchDonut', 'Tỷ lệ dự đoán SPAM / HAM')}
        </div>`;

        // per-email explanation
        if (rows.length) {
            const idx = Math.min(state.explainIndex, rows.length - 1);
            const r = rows[idx];
            const p = r.predictions[key];
            html += `<h4 class="adv-section"><i class="fa-solid fa-magnifying-glass-chart"></i> Giải thích quyết định cho từng email</h4>
                <div class="adv-explain-bar">
                    <label>Email: <select id="advExplainSelect">${rows.map((x, i) => `<option value="${i}" ${i === idx ? 'selected' : ''}>${esc(x.filename)} — ${esc(x.subject).slice(0, 60)}</option>`).join('')}</select></label>
                    <span class="badge ${p.label === 'spam' ? 'badge-spam' : 'badge-ham'}">${p.label === 'spam' ? 'SPAM' : 'HAM'} — P(spam) = ${pct(p.prob_spam)}</span>
                    ${state.truth[r.filename] ? `<span class="adv-note">Thực tế: <b>${state.truth[r.filename].toUpperCase()}</b> ${state.truth[r.filename] === p.label ? '✔ đúng' : '✘ sai'}</span>` : ''}
                </div>
                ${kpis([
                    { label: 'Số token sau tiền xử lý', value: int(r.text_stats?.tokens) },
                    { label: 'Token khác nhau', value: int(r.text_stats?.unique_tokens) },
                    { label: 'Thuật ngữ có trong từ điển TF-IDF', value: int(r.text_stats?.tfidf_terms), hint: 'Unigram + bigram có trong 168.495 đặc trưng' },
                    { label: 'Tiền xử lý', value: `${num(r.timing?.preprocess_ms, 2)} ms` },
                    { label: 'Vector hóa TF-IDF', value: `${num(r.timing?.vectorize_ms, 2)} ms` },
                    { label: `Dự đoán (${NAMES[key]})`, value: `${num(p.inference_ms, 2)} ms` },
                ])}
                ${explainHTML(key, p.explanation)}`;
        }

        // ---------------- Part B: test set
        html += `<h4 class="adv-section"><i class="fa-solid fa-flask"></i> B. Hiệu năng trên tập kiểm thử ${state.report ? `(${int(state.report.dataset.test_rows)} email: ${int(state.report.dataset.test_ham)} ham, ${int(state.report.dataset.test_spam)} spam)` : ''}</h4>`;
        if (!rep) {
            html += `<p class="adv-note adv-hint">${esc(state.reportError || 'Đang tải báo cáo...')}</p>`;
            return html;
        }
        const t = rep.metrics;
        html += kpis([
            { label: 'Accuracy', value: pct(t.accuracy) },
            { label: 'Precision (spam)', value: pct(t.precision) },
            { label: 'Recall (spam)', value: pct(t.recall) },
            { label: 'F1-score', value: pct(t.f1) },
            { label: 'Specificity (ham)', value: pct(t.specificity) },
            { label: 'Balanced accuracy', value: pct(t.balanced_accuracy) },
            { label: 'MCC', value: num(t.mcc), hint: 'Matthews correlation coefficient (−1 → 1)' },
            { label: 'ROC-AUC', value: num(t.roc_auc) },
            { label: 'PR-AUC (AP)', value: num(t.pr_auc) },
            { label: 'Tỷ lệ chặn nhầm ham (FPR)', value: pct(t.false_positive_rate), cls: 'spam' },
            { label: 'Tỷ lệ lọt spam (FNR)', value: pct(t.false_negative_rate), cls: 'spam' },
            { label: 'Dự đoán / email (theo lô)', value: `${num(rep.inference_ms_per_email, 3)} ms`, hint: 'predict_proba trên cả 1.235 email rồi chia đều; dự đoán từng email riêng lẻ (phần A) chậm hơn vì có chi phí cố định mỗi lần gọi' },
        ]);
        html += `<div class="adv-grid-2">
            <div>${confusionHTML(t.confusion_matrix, 'Confusion matrix trên tập kiểm thử')}</div>
            <div>${perClassHTML(rep)}${paramsHTML(key, rep)}</div></div>
            <div class="adv-charts">
                ${chartCard('advRoc', 'Đường cong ROC', `AUC = ${num(t.roc_auc)}`)}
                ${chartCard('advPr', 'Đường cong Precision – Recall', `AP = ${num(t.pr_auc)}`)}
                ${chartCard('advHist', 'Phân bố xác suất SPAM theo lớp thực tế', 'Hai lớp càng tách xa nhau → mô hình càng chắc chắn')}
                ${chartCard('advThr', 'Ảnh hưởng của ngưỡng quyết định', 'Precision, Recall, F1 và tỷ lệ chặn nhầm ham khi thay đổi ngưỡng P(spam)')}
                ${specificChartsHTML(key, rep)}
            </div>
            ${key === 'decision_tree' ? `<div class="adv-rules"><b>Luật của cây quyết định</b> <span class="adv-note">(weights = [ham, spam] trên tập huấn luyện)</span><pre>${esc(rep.rules)}</pre></div>` : ''}`;
        return html;
    }

    function perClassHTML(rep) {
        const row = (c) => `<tr><td><b>${c.toUpperCase()}</b></td><td>${pct(rep.per_class[c].precision)}</td><td>${pct(rep.per_class[c].recall)}</td><td>${pct(rep.per_class[c]['f1-score'])}</td><td>${int(rep.per_class[c].support)}</td></tr>`;
        return `<table class="adv-table"><thead><tr><th>Lớp</th><th>Precision</th><th>Recall</th><th>F1</th><th>Số email</th></tr></thead>
            <tbody>${row('ham')}${row('spam')}</tbody></table>`;
    }

    function paramsHTML(key, rep) {
        const labels = {
            alpha: 'Laplace smoothing (alpha)', fit_prior: 'Học xác suất tiên nghiệm', class_prior_ham: 'P(ham) tiên nghiệm',
            class_prior_spam: 'P(spam) tiên nghiệm', features: 'Số đặc trưng TF-IDF', n_neighbors: 'Số láng giềng (k)',
            metric: 'Độ đo khoảng cách', weights: 'Trọng số phiếu bầu', algorithm: 'Thuật toán tìm kiếm',
            stored_samples: 'Số email huấn luyện lưu trữ', stored_spam: '— trong đó spam', stored_ham: '— trong đó ham',
            evidence_eps: 'Hệ số làm trơn eps', evidence_cross_fit: 'Cross-fitting (số fold)', criterion: 'Tiêu chí chia',
            max_depth: 'Độ sâu tối đa', min_samples_leaf: 'Số mẫu tối thiểu ở lá', depth: 'Độ sâu thực tế',
            leaves: 'Số lá', tree_features: 'Số đặc trưng đầu vào của cây',
        };
        const rows = Object.entries(rep.params).map(([k, v]) => `<tr><td>${esc(labels[k] || k)}</td><td><b>${esc(v)}</b></td></tr>`).join('');
        return `<table class="adv-table adv-params"><thead><tr><th colspan="2">Tham số mô hình</th></tr></thead><tbody>${rows}
            <tr><td>Kích thước file mô hình</td><td><b>${num(rep.model_size_kb, 1)} KB</b></td></tr></tbody></table>`;
    }

    function specificChartsHTML(key, rep) {
        if (key === 'naive_bayes') {
            return chartCard('advTopSpam', 'Từ đặc trưng cho SPAM', esc(rep.top_words_note), true)
                + chartCard('advTopHam', 'Từ đặc trưng cho HAM', esc(rep.top_words_note), true);
        }
        if (key === 'knn') {
            return chartCard('advVotes', 'Phân bố số phiếu SPAM trong 5 láng giềng', 'Chồng theo nhãn thực tế; ≥ 3 phiếu → dự đoán SPAM')
                + chartCard('advSim', 'Độ tương đồng cosine với láng giềng gần nhất',
                    `TB khi dự đoán đúng: ${num(rep.similarity.mean_nearest_correct, 3)} • khi sai: ${num(rep.similarity.mean_nearest_wrong, 3)}`);
        }
        return chartCard('advImp', 'Mức quan trọng của 4 đặc trưng bằng chứng', 'Gini importance trong cây')
            + chartCard('advNet', 'Phân bố net_evidence theo lớp thực tế', 'Âm → nghiêng HAM, dương → nghiêng SPAM')
            + chartCard('advTopSpam', 'Từ có r_w cao nhất (nghiêng SPAM)', esc(rep.top_words_note), true)
            + chartCard('advTopHam', 'Từ có r_w thấp nhất (nghiêng HAM)', esc(rep.top_words_note), true);
    }

    function explainHTML(key, e) {
        if (!e) return '';
        if (e.error) return `<p class="adv-note adv-hint">Không giải thích được: ${esc(e.error)}</p>`;
        if (key === 'naive_bayes') {
            return `<div class="adv-explain">
                <p class="adv-note">log-odds(spam/ham) = log tỷ lệ tiên nghiệm (<b>${num(e.log_prior_ratio, 3)}</b>) + tổng đóng góp của các từ (<b>${num(e.words_log_odds, 3)}</b>) = <b>${num(e.total_log_odds, 3)}</b> → ${e.total_log_odds > 0 ? 'SPAM' : 'HAM'}.</p>
                <div class="adv-charts">${chartCard('advExplainWords', 'Các từ ảnh hưởng mạnh nhất đến quyết định', 'Đóng góp = TF-IDF × [log P(từ|spam) − log P(từ|ham)]; đỏ: đẩy về SPAM, xanh: đẩy về HAM', true)}</div></div>`;
        }
        if (key === 'knn') {
            const rows = e.neighbors.map((n) => `<tr><td>${n.rank}</td><td><span class="badge ${n.label === 'spam' ? 'badge-spam' : 'badge-ham'}">${n.label.toUpperCase()}</span></td><td>${num(n.similarity, 4)}</td><td>${num(1 - n.similarity, 4)}</td></tr>`).join('');
            return `<div class="adv-explain adv-grid-2">
                <div><p class="adv-note">${e.k} láng giềng gần nhất (độ đo <b>${esc(e.metric)}</b>) bỏ phiếu: <b>${e.spam_votes}</b> SPAM / <b>${e.k - e.spam_votes}</b> HAM → ${e.spam_votes * 2 > e.k ? 'SPAM' : 'HAM'}.</p>
                    <table class="adv-table"><thead><tr><th>Hạng</th><th>Nhãn</th><th>Độ tương đồng</th><th>Khoảng cách</th></tr></thead><tbody>${rows}</tbody></table></div>
                <div class="adv-charts">${chartCard('advExplainNeighbors', 'Độ tương đồng với các láng giềng', 'Màu theo nhãn của email huấn luyện')}</div></div>`;
        }
        const path = e.path.map((s) => (s.leaf
            ? `<li class="leaf">Lá: P(spam) = <b>${pct(s.prob_spam)}</b> (${int(s.samples)} email huấn luyện) → ${s.prob_spam >= 0.5 ? 'SPAM' : 'HAM'}</li>`
            : `<li><code>${esc(s.feature)}</code> = <b>${num(s.value, 3)}</b> ${s.op} ${num(s.threshold, 3)}</li>`)).join('');
        return `<div class="adv-explain adv-grid-2">
            <div><p class="adv-note">Đường đi trong cây (dựa trên 4 đặc trưng bằng chứng của email):</p><ol class="adv-path">${path}</ol></div>
            <div class="adv-charts">${chartCard('advExplainEvidence', 'Giá trị 4 đặc trưng bằng chứng', 'net_evidence = spam_evidence − ham_evidence')}</div>
            </div>
            <div class="adv-charts">${chartCard('advExplainWords', 'Các từ đóng góp nhiều nhất vào bằng chứng', 'Đóng góp = trọng số TF-IDF chuẩn hóa × r_w; đỏ: nghiêng SPAM, xanh: nghiêng HAM', true)}</div>`;
    }

    // ---------------------------------------------------------------- draw model tab
    function drawModel(key) {
        const rows = valid().filter((r) => r.predictions && r.predictions[key]);
        const probs = rows.map((r) => r.predictions[key].prob_spam ?? 0);
        makeChart('advBatchProb', {
            type: 'bar',
            data: { labels: rows.map((r) => r.filename), datasets: [{ label: 'P(spam)', data: probs, backgroundColor: probs.map((p) => (p >= 0.5 ? SPAM : HAM)), borderRadius: 4 }] },
            options: {
                indexAxis: 'y',
                scales: { x: { min: 0, max: 1, ticks: { callback: (v) => `${v * 100}%` }, grid: { color: GRID } }, y: { grid: { display: false } } },
                plugins: { legend: { display: false }, threshold: { value: 0.5, axis: 'x', label: 'ngưỡng 0.5' },
                    tooltip: { callbacks: { label: (c) => `P(spam) = ${pct(c.raw)}` } } },
            },
        });
        const spam = rows.filter((r) => r.predictions[key].label === 'spam').length;
        makeChart('advBatchDonut', {
            type: 'doughnut',
            data: { labels: ['SPAM', 'HAM'], datasets: [{ data: [spam, rows.length - spam], backgroundColor: [SPAM, HAM] }] },
            options: { cutout: '60%', plugins: { legend: { position: 'bottom' } } },
        });

        // explanation charts
        if (rows.length) {
            const e = rows[Math.min(state.explainIndex, rows.length - 1)].predictions[key].explanation;
            if (e && !e.error) {
                if (e.top_words) drawWordContrib('advExplainWords', e.top_words);
                if (e.neighbors) {
                    makeChart('advExplainNeighbors', {
                        type: 'bar',
                        data: { labels: e.neighbors.map((n) => `#${n.rank} (${n.label.toUpperCase()})`), datasets: [{ label: 'Độ tương đồng cosine', data: e.neighbors.map((n) => n.similarity), backgroundColor: e.neighbors.map((n) => (n.label === 'spam' ? SPAM : HAM)), borderRadius: 4 }] },
                        options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, grid: { color: GRID } }, x: { grid: { display: false } } } },
                    });
                }
                if (e.evidence) {
                    const names = ['spam_evidence', 'ham_evidence', 'net_evidence', 'spam_word_share'].filter((n) => n in e.evidence);
                    makeChart('advExplainEvidence', {
                        type: 'bar',
                        data: { labels: names, datasets: [{ label: 'Giá trị', data: names.map((n) => e.evidence[n]), backgroundColor: names.map((n) => (n.startsWith('ham') ? HAM : n.startsWith('net') ? (e.evidence[n] > 0 ? SPAM : HAM) : n.startsWith('spam_word') ? '#f97316' : SPAM)), borderRadius: 4 }] },
                        options: { plugins: { legend: { display: false } }, scales: { y: { grid: { color: GRID } }, x: { grid: { display: false } } } },
                    });
                }
            }
        }

        const rep = state.report && state.report.models[key];
        if (!rep) return;
        drawRoc('advRoc', [{ key, rep }]);
        drawPr('advPr', [{ key, rep }]);
        const h = rep.probability_histogram;
        const binLabels = h.edges.slice(0, -1).map((e, i) => `${Math.round(e * 100)}–${Math.round(h.edges[i + 1] * 100)}%`);
        makeChart('advHist', {
            type: 'bar',
            data: { labels: binLabels, datasets: [
                { label: 'Thực tế HAM', data: h.ham, backgroundColor: HAM },
                { label: 'Thực tế SPAM', data: h.spam, backgroundColor: SPAM }] },
            options: { scales: { y: { type: 'logarithmic', title: { display: true, text: 'Số email (thang log)' }, grid: { color: GRID } }, x: { ticks: { maxRotation: 60, font: { size: 9 } }, grid: { display: false } } } },
        });
        makeChart('advThr', {
            type: 'line',
            data: { labels: rep.thresholds.map((t) => t.threshold.toFixed(2)), datasets: [
                { label: 'Precision', data: rep.thresholds.map((t) => t.precision), borderColor: '#2563eb', backgroundColor: '#2563eb', tension: 0.2 },
                { label: 'Recall', data: rep.thresholds.map((t) => t.recall), borderColor: '#f59e0b', backgroundColor: '#f59e0b', tension: 0.2 },
                { label: 'F1', data: rep.thresholds.map((t) => t.f1), borderColor: '#8b5cf6', backgroundColor: '#8b5cf6', tension: 0.2 },
                { label: 'Tỷ lệ chặn nhầm ham', data: rep.thresholds.map((t) => t.false_positive_rate), borderColor: SPAM, backgroundColor: SPAM, borderDash: [5, 4], pointStyle: 'line', tension: 0.2 }] },
            options: { interaction: { mode: 'index', intersect: false },
                scales: { y: { min: 0, max: 1, grid: { color: GRID } }, x: { title: { display: true, text: 'Ngưỡng P(spam)' }, grid: { display: false } } },
                plugins: { threshold: { value: rep.thresholds.findIndex((t) => Math.abs(t.threshold - 0.5) < 1e-9), axis: 'x', label: 'mặc định 0.5' } } },
        });

        if (key === 'naive_bayes' || key === 'decision_tree') {
            drawTopWords('advTopSpam', rep.top_words.spam, SPAM);
            drawTopWords('advTopHam', rep.top_words.ham, HAM);
        }
        if (key === 'knn') {
            const v = rep.vote_distribution;
            makeChart('advVotes', {
                type: 'bar',
                data: { labels: v.map((x) => `${x.spam_votes}/5 phiếu spam`), datasets: [
                    { label: 'Thực tế HAM', data: v.map((x) => x.actual_ham), backgroundColor: HAM },
                    { label: 'Thực tế SPAM', data: v.map((x) => x.actual_spam), backgroundColor: SPAM }] },
                options: { scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid: { color: GRID } } } },
            });
            const s = rep.similarity.histogram_nearest;
            makeChart('advSim', {
                type: 'bar',
                data: { labels: s.edges.slice(0, -1).map((e, i) => `${e.toFixed(2)}–${s.edges[i + 1].toFixed(2)}`), datasets: [{ label: 'Số email kiểm thử', data: s.counts, backgroundColor: COLORS.knn }] },
                options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxRotation: 60, font: { size: 9 } }, grid: { display: false } }, y: { grid: { color: GRID } } } },
            });
        }
        if (key === 'decision_tree') {
            makeChart('advImp', {
                type: 'bar',
                data: { labels: rep.feature_importance.map((f) => f.feature), datasets: [{ label: 'Importance', data: rep.feature_importance.map((f) => f.importance), backgroundColor: COLORS.decision_tree, borderRadius: 4 }] },
                options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { min: 0, max: 1, grid: { color: GRID } }, y: { grid: { display: false } } } },
            });
            const n = rep.net_evidence_histogram;
            makeChart('advNet', {
                type: 'bar',
                data: { labels: n.edges.slice(0, -1).map((e) => e.toFixed(1)), datasets: [
                    { label: 'Thực tế HAM', data: n.ham, backgroundColor: HAM },
                    { label: 'Thực tế SPAM', data: n.spam, backgroundColor: SPAM }] },
                options: { scales: { x: { title: { display: true, text: 'net_evidence' }, grid: { display: false } }, y: { grid: { color: GRID } } } },
            });
        }
    }

    function drawWordContrib(id, words) {
        const items = [...words.spam.map((w) => ({ ...w })), ...words.ham.map((w) => ({ ...w }))].sort((a, b) => b.value - a.value);
        makeChart(id, {
            type: 'bar',
            data: { labels: items.map((w) => w.word), datasets: [{ label: 'Đóng góp', data: items.map((w) => w.value), backgroundColor: items.map((w) => (w.value > 0 ? SPAM : HAM)), borderRadius: 3 }] },
            options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: GRID } }, y: { grid: { display: false } } } },
        });
    }

    function drawTopWords(id, words, color) {
        makeChart(id, {
            type: 'bar',
            data: { labels: words.map((w) => w.word), datasets: [{ label: 'log-ratio', data: words.map((w) => w.score), backgroundColor: color, borderRadius: 3 }] },
            options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: GRID } }, y: { grid: { display: false }, ticks: { font: { size: 11 } } } } },
        });
    }

    function drawRoc(id, series) {
        makeChart(id, {
            type: 'line',
            data: { datasets: [
                ...series.map(({ key, rep }) => ({ label: `${NAMES[key]} (AUC ${num(rep.metrics.roc_auc, 3)})`, data: rep.roc_curve.fpr.map((x, i) => ({ x, y: rep.roc_curve.tpr[i] })), borderColor: COLORS[key], backgroundColor: COLORS[key], pointRadius: 0, borderWidth: 2, stepped: false })),
                { label: 'Ngẫu nhiên', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#94a3b8', borderDash: [5, 4], pointRadius: 0, borderWidth: 1 }] },
            options: { scales: { x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'False Positive Rate (ham bị chặn nhầm)' }, grid: { color: GRID } }, y: { min: 0, max: 1, title: { display: true, text: 'True Positive Rate (Recall)' }, grid: { color: GRID } } } },
        });
    }

    function drawPr(id, series) {
        makeChart(id, {
            type: 'line',
            data: { datasets: series.map(({ key, rep }) => ({ label: `${NAMES[key]} (AP ${num(rep.metrics.pr_auc, 3)})`, data: rep.pr_curve.recall.map((x, i) => ({ x, y: rep.pr_curve.precision[i] })), borderColor: COLORS[key], backgroundColor: COLORS[key], pointRadius: 0, borderWidth: 2 })) },
            options: { scales: { x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'Recall' }, grid: { color: GRID } }, y: { min: 0, max: 1.02, title: { display: true, text: 'Precision' }, grid: { color: GRID } } } },
        });
    }

    // =========================================================== COMPARE TAB
    function compareHTML() {
        const rows = valid();
        const table = rows.map((r) => {
            const labels = state.models.map((k) => r.predictions[k] && r.predictions[k].label).filter(Boolean);
            const agree = labels.every((l) => l === labels[0]);
            return `<tr><td><b>${esc(r.filename)}</b></td><td>${state.truth[r.filename] ? state.truth[r.filename].toUpperCase() : '—'}</td>
                ${state.models.map((k) => { const p = r.predictions[k]; return p ? `<td><span class="badge ${p.label === 'spam' ? 'badge-spam' : 'badge-ham'}">${p.label.toUpperCase()}</span> <span class="adv-note">${pct(p.prob_spam, 1)}</span></td>` : '<td>—</td>'; }).join('')}
                <td>${agree ? '<span class="badge badge-ham">Đồng thuận</span>' : '<span class="badge badge-neutral">Khác nhau</span>'}</td></tr>`;
        }).join('');
        const bm = state.models.map((k) => ({ k, m: batchMetrics(k) }));
        const anyLabels = bm.some((x) => x.m);
        let html = `<h4 class="adv-section"><i class="fa-solid fa-envelope-open-text"></i> A. So sánh trên ${rows.length} email vừa phân tích</h4>
            <div class="table-responsive"><table class="adv-table"><thead><tr><th>Email</th><th>Thực tế</th>${state.models.map((k) => `<th>${NAMES[k]}<br><span class="adv-note">nhãn • P(spam)</span></th>`).join('')}<th>Kết luận</th></tr></thead><tbody>${table}</tbody></table></div>`;
        if (anyLabels) {
            html += `<div class="table-responsive"><table class="adv-table"><thead><tr><th>Mô hình</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Specificity</th><th>Email có nhãn</th></tr></thead><tbody>
                ${bm.map(({ k, m }) => `<tr><td><b style="color:${COLORS[k]}">●</b> ${NAMES[k]}</td><td>${pct(m?.accuracy)}</td><td>${pct(m?.precision)}</td><td>${pct(m?.recall)}</td><td>${pct(m?.f1)}</td><td>${pct(m?.specificity)}</td><td>${m ? m.n : 0}</td></tr>`).join('')}</tbody></table></div>`;
        }
        html += `<div class="adv-charts">
            ${chartCard('advCmpBatch', 'P(spam) của từng email theo từng mô hình', 'Ngưỡng quyết định 0.5', rows.length > 6)}
            ${chartCard('advCmpTime', 'Thời gian dự đoán trung bình trên các email vừa phân tích', 'ms / email (predict + predict_proba)')}
        </div>`;
        html += `<h4 class="adv-section"><i class="fa-solid fa-flask"></i> B. So sánh trên tập kiểm thử ${state.report ? `(${int(state.report.dataset.test_rows)} email)` : ''}</h4>`;
        if (!state.report) return html + `<p class="adv-note adv-hint">${esc(state.reportError || 'Đang tải báo cáo...')}</p>`;
        const metrics = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['specificity', 'Specificity'], ['balanced_accuracy', 'Balanced acc.'], ['mcc', 'MCC'], ['roc_auc', 'ROC-AUC'], ['pr_auc', 'PR-AUC']];
        const best = {};
        metrics.forEach(([m]) => { best[m] = Math.max(...state.models.map((k) => state.report.models[k].metrics[m])); });
        html += `<div class="table-responsive"><table class="adv-table adv-compare"><thead><tr><th>Mô hình</th>${metrics.map(([, l]) => `<th>${l}</th>`).join('')}<th>FP</th><th>FN</th><th>ms/email (theo lô)</th></tr></thead><tbody>
            ${state.models.map((k) => { const t = state.report.models[k].metrics; return `<tr><td><b style="color:${COLORS[k]}">●</b> ${NAMES[k]}</td>
                ${metrics.map(([m]) => `<td class="${t[m] === best[m] ? 'adv-best' : ''}">${['mcc', 'roc_auc', 'pr_auc'].includes(m) ? num(t[m]) : pct(t[m])}</td>`).join('')}
                <td>${t.confusion_matrix.fp}</td><td>${t.confusion_matrix.fn}</td><td>${num(state.report.models[k].inference_ms_per_email, 3)}</td></tr>`; }).join('')}
            </tbody></table><p class="adv-note">Ô tô xanh: tốt nhất. FP = email ham bị chặn nhầm, FN = email spam lọt lưới.</p></div>
            <div class="adv-charts">
                ${chartCard('advCmpMetrics', 'So sánh các chỉ số trên tập kiểm thử')}
                ${chartCard('advCmpErrors', 'Số lỗi trên tập kiểm thử', 'FP: ham bị chặn nhầm • FN: spam lọt lưới')}
                ${chartCard('advCmpRoc', 'Đường cong ROC của các mô hình')}
                ${chartCard('advCmpPr', 'Đường cong Precision – Recall của các mô hình')}
            </div>`;
        return html;
    }

    function drawCompare() {
        const rows = valid();
        makeChart('advCmpBatch', {
            type: 'bar',
            data: { labels: rows.map((r) => r.filename), datasets: state.models.map((k) => ({ label: NAMES[k], data: rows.map((r) => (r.predictions[k] ? r.predictions[k].prob_spam : null)), backgroundColor: COLORS[k], borderRadius: 3 })) },
            options: { indexAxis: 'y', scales: { x: { min: 0, max: 1, ticks: { callback: (v) => `${v * 100}%` }, grid: { color: GRID } }, y: { grid: { display: false } } },
                plugins: { threshold: { value: 0.5, axis: 'x', label: 'ngưỡng 0.5' } } },
        });
        const avg = (k) => { const v = rows.map((r) => r.predictions[k]?.inference_ms).filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0; };
        makeChart('advCmpTime', {
            type: 'bar',
            data: { labels: state.models.map((k) => NAMES[k]), datasets: [{ label: 'ms / email', data: state.models.map(avg), backgroundColor: state.models.map((k) => COLORS[k]), borderRadius: 4 }] },
            options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, grid: { color: GRID } }, x: { grid: { display: false } } } },
        });
        if (!state.report) return;
        const keys = ['accuracy', 'precision', 'recall', 'f1', 'specificity', 'roc_auc'];
        const labels = ['Accuracy', 'Precision', 'Recall', 'F1', 'Specificity', 'ROC-AUC'];
        makeChart('advCmpMetrics', {
            type: 'bar',
            data: { labels, datasets: state.models.map((k) => ({ label: NAMES[k], data: keys.map((m) => state.report.models[k].metrics[m]), backgroundColor: COLORS[k], borderRadius: 3 })) },
            options: { scales: { y: { min: 0.7, max: 1, grid: { color: GRID } }, x: { grid: { display: false } } },
                plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${pct(c.raw)}` } } } },
        });
        makeChart('advCmpErrors', {
            type: 'bar',
            data: { labels: state.models.map((k) => NAMES[k]), datasets: [
                { label: 'FP (ham bị chặn nhầm)', data: state.models.map((k) => state.report.models[k].metrics.confusion_matrix.fp), backgroundColor: '#f97316' },
                { label: 'FN (spam lọt lưới)', data: state.models.map((k) => state.report.models[k].metrics.confusion_matrix.fn), backgroundColor: SPAM }] },
            options: { scales: { y: { beginAtZero: true, grid: { color: GRID } }, x: { grid: { display: false } } } },
        });
        const series = state.models.map((k) => ({ key: k, rep: state.report.models[k] }));
        drawRoc('advCmpRoc', series);
        drawPr('advCmpPr', series);
    }

    // =========================================================== exports
    function exportJSON() {
        const payload = {
            generated_at: new Date().toISOString(),
            models: state.models,
            actual_labels: state.truth,
            batch_metrics: Object.fromEntries(state.models.map((k) => [k, batchMetrics(k)])),
            emails: state.results,
            test_set_report: state.report,
        };
        download(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }), 'phan_tich_nang_cao.json');
    }

    function exportCSV() {
        const head = ['filename', 'subject', 'actual', 'tokens', 'tfidf_terms',
            ...state.models.flatMap((k) => [`${k}_label`, `${k}_prob_spam`, `${k}_inference_ms`])];
        const quote = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
        const lines = valid().map((r) => [r.filename, r.subject, state.truth[r.filename] || '', r.text_stats?.tokens, r.text_stats?.tfidf_terms,
            ...state.models.flatMap((k) => { const p = r.predictions[k] || {}; return [p.label, p.prob_spam, p.inference_ms]; })].map(quote).join(','));
        download(new Blob(['﻿' + [head.join(','), ...lines].join('\n')], { type: 'text/csv' }), 'phan_tich_nang_cao.csv');
    }

    function download(blob, name) {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = name;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }

    document.addEventListener('DOMContentLoaded', () => {
        const j = $('advExportJson'), c = $('advExportCsv');
        if (j) j.addEventListener('click', exportJSON);
        if (c) c.addEventListener('click', exportCSV);
    });

    window.AdvancedAnalysis = { render };
})();
