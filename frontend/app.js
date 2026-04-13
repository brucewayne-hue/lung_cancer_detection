/**
 * Lung Cancer Detection — Frontend Application
 * Fetch API calls, DOM manipulation, animations
 */

const API_BASE = window.location.origin;

// ═══════════════════════════════════════════════════
//  DOM References
// ═══════════════════════════════════════════════════

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Navbar
const navTabs = $$('.nav-tab');
const tabContents = $$('.tab-content');
const apiStatus = $('#api-status');

// Predict tab
const uploadZone = $('#upload-zone');
const fileInput = $('#file-input');
const previewImage = $('#preview-image');
const uploadPlaceholder = $('#upload-placeholder');
const predictBtn = $('#predict-btn');
const modelSelect = $('#model-select');
const resultsPlaceholder = $('#results-placeholder');
const resultsContent = $('#results-content');
const predictionBanner = $('#prediction-banner');
const predictionLabel = $('#prediction-label');
const predictionConfidence = $('#prediction-confidence');
const probabilityBars = $('#probability-bars');
const inferenceTime = $('#inference-time');

// Explain tab
const explainUploadZone = $('#explain-upload-zone');
const explainFileInput = $('#explain-file-input');
const explainPreview = $('#explain-preview');
const explainUploadPlaceholder = $('#explain-upload-placeholder');
const explainModelSelect = $('#explain-model-select');
const gradcamBtn = $('#gradcam-btn');
const limeBtn = $('#lime-btn');

// Loading
const loadingOverlay = $('#loading-overlay');
const loaderText = $('#loader-text');

// State
let currentFile = null;
let explainFile = null;

// ═══════════════════════════════════════════════════
//  Tab Navigation
// ═══════════════════════════════════════════════════

navTabs.forEach(tab => {
    tab.addEventListener('click', () => {
        const target = tab.dataset.tab;
        navTabs.forEach(t => t.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        tab.classList.add('active');
        $(`#content-${target}`).classList.add('active');

        // Load data for dashboard tab
        if (target === 'dashboard') {
            loadDashboardData();
        }
    });
});

// ═══════════════════════════════════════════════════
//  File Upload — Predict Tab
// ═══════════════════════════════════════════════════

function setupUpload(zone, input, preview, placeholder, onFileLoaded) {
    zone.addEventListener('click', (e) => {
        if (e.target === preview) return;
        input.click();
    });

    zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('drag-over');
    });

    zone.addEventListener('dragleave', () => {
        zone.classList.remove('drag-over');
    });

    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleFile(file, preview, placeholder, onFileLoaded);
        }
    });

    input.addEventListener('change', () => {
        if (input.files[0]) {
            handleFile(input.files[0], preview, placeholder, onFileLoaded);
        }
    });
}

function handleFile(file, preview, placeholder, onFileLoaded) {
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.classList.remove('hidden');
        placeholder.classList.add('hidden');
        if (onFileLoaded) onFileLoaded(file);
    };
    reader.readAsDataURL(file);
}

setupUpload(uploadZone, fileInput, previewImage, uploadPlaceholder, (file) => {
    currentFile = file;
    predictBtn.disabled = false;
    // Reset results
    resultsContent.classList.add('hidden');
    resultsPlaceholder.classList.remove('hidden');
});

setupUpload(explainUploadZone, explainFileInput, explainPreview, explainUploadPlaceholder, (file) => {
    explainFile = file;
    gradcamBtn.disabled = false;
    limeBtn.disabled = false;
});

// ═══════════════════════════════════════════════════
//  Prediction
// ═══════════════════════════════════════════════════

predictBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    showLoading('Analyzing CT scan…');
    const startTime = performance.now();

    try {
        const formData = new FormData();
        formData.append('file', currentFile);
        formData.append('model_name', modelSelect.value);

        const resp = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        const elapsed = Math.round(performance.now() - startTime);
        renderPrediction(data, elapsed);
    } catch (err) {
        console.error('Prediction error:', err);
        alert('Prediction failed. Is the API running?');
    } finally {
        hideLoading();
    }
});

function renderPrediction(data, elapsed) {
    resultsPlaceholder.classList.add('hidden');
    resultsContent.classList.remove('hidden');

    // Update Action Plan
    const actionPlanCard = $('#action-plan-card');
    if (actionPlanCard) {
        actionPlanCard.classList.remove('hidden');
        updateActionPlan(data.prediction);
    }

    // Banner
    predictionBanner.className = `prediction-banner ${data.prediction}`;
    predictionLabel.textContent = data.prediction.replace(/_/g, ' ');
    predictionConfidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;

    // Inference time
    inferenceTime.textContent = `${elapsed}ms`;

    // Probability bars
    const classNames = ['adenocarcinoma', 'large_cell_carcinoma', 'squamous_cell_carcinoma', 'normal'];
    const classLabels = ['Adenocarcinoma', 'Large Cell', 'Squamous Cell', 'Normal'];

    probabilityBars.innerHTML = '';
    classNames.forEach((cls, i) => {
        const prob = data.probabilities[cls] || 0;
        const pct = (prob * 100).toFixed(1);

        const row = document.createElement('div');
        row.className = 'prob-row';
        row.innerHTML = `
            <span class="prob-name">${classLabels[i]}</span>
            <div class="prob-bar-wrapper">
                <div class="prob-bar c${i}" style="width: 0%"></div>
            </div>
            <span class="prob-value">${pct}%</span>
        `;
        probabilityBars.appendChild(row);

        // Animate bar after a brief delay
        requestAnimationFrame(() => {
            setTimeout(() => {
                row.querySelector('.prob-bar').style.width = `${pct}%`;
            }, 50 + i * 100);
        });
    });
}

function updateActionPlan(prediction) {
    const roadmapList = $('#roadmap-list');
    const remediesContent = $('#remedies-content');
    const badge = $('#action-plan-badge');
    
    if (!roadmapList || !remediesContent || !badge) return;

    // Common roadmap
    let roadmapHTML = `
        <li>
            <div class="step-icon">1</div>
            <div class="step-text"><strong>Stay Calm:</strong> Remember this is an AI screening tool, not a definitive medical diagnosis.</div>
        </li>
        <li>
            <div class="step-icon">2</div>
            <div class="step-text"><strong>Gather Records:</strong> Compile your previous medical records, CT scans, and list of symptoms.</div>
        </li>
        <li>
            <div class="step-icon">3</div>
            <div class="step-text"><strong>Consult a Specialist:</strong> Schedule an appointment with a pulmonologist or oncologist immediately.</div>
        </li>
        <li>
            <div class="step-icon">4</div>
            <div class="step-text"><strong>Confirmatory Tests:</strong> Expect further diagnostic procedures like a biopsy or PET scan.</div>
        </li>
    `;

    if (prediction === 'normal') {
        roadmapHTML = `
            <li>
                <div class="step-icon">1</div>
                <div class="step-text"><strong>Review Results:</strong> The AI indicates a normal scan, but do not ignore persistent symptoms.</div>
            </li>
            <li>
                <div class="step-icon">2</div>
                <div class="step-text"><strong>Routine Checkup:</strong> Maintain your regular health checkups with your primary care physician.</div>
            </li>
            <li>
                <div class="step-icon">3</div>
                <div class="step-text"><strong>Healthy Lifestyle:</strong> Continue practicing good lung health habits (e.g., no smoking, exercise).</div>
            </li>
        `;
        badge.textContent = 'Normal Maintenance';
        badge.className = 'xai-badge superpixel'; // green
    } else {
        badge.textContent = 'Medical Attention Advised';
        badge.className = 'xai-badge gradient'; // red
    }

    roadmapList.innerHTML = roadmapHTML;

    // Remedies / Guidelines based on type
    let remediesText = '';
    switch (prediction) {
        case 'adenocarcinoma':
            remediesText = `
                <p><strong>Adenocarcinoma</strong> typically develops on the outer boundaries of the lungs and is most common in both smokers and non-smokers.</p>
                <ul>
                    <li><strong>Avoid Irritants:</strong> Strictly avoid secondhand smoke, air pollution, and chemical fumes.</li>
                    <li><strong>Symptom Logging:</strong> Maintain a daily diary of symptoms such as fatigue, persistent cough, or unexplained weight loss.</li>
                    <li><strong>Breathing Exercises:</strong> Practice gentle diaphragmatic breathing if you experience shortness of breath, ensuring not to overexert yourself.</li>
                    <li><strong>Hydration & Diet:</strong> Keep well-hydrated and consume a nutrient-dense diet to keep your immune system strong before treatments begin.</li>
                </ul>
            `;
            break;
        case 'large_cell_carcinoma':
            remediesText = `
                <p><strong>Large Cell Carcinoma</strong> is a fast-growing form of lung cancer that can appear anywhere in the lungs.</p>
                <ul>
                    <li><strong>Urgency:</strong> Due to its typical rapid growth, prioritize securing a consultation as soon as possible.</li>
                    <li><strong>Rest & Conserve Energy:</strong> Fatigue can escalate quickly; prioritize rest and avoid strenuous activities.</li>
                    <li><strong>Pain Management:</strong> If experiencing chest pain, discuss safe over-the-counter pain relievers with a pharmacist or general practitioner while waiting for the specialist.</li>
                    <li><strong>Support System:</strong> Engage your friends or family early, as you may need assistance with daily tasks and accompanying you to fast-tracked appointments.</li>
                </ul>
            `;
            break;
        case 'squamous_cell_carcinoma':
            remediesText = `
                <p><strong>Squamous Cell Carcinoma</strong> often originates in the central part of the lungs, typically in the major airways (bronchi).</p>
                <ul>
                    <li><strong>Managing Cough & Bleeding:</strong> This type often causes a persistent cough. Use a humidifier at home to soothe airways. If you cough up blood, seek emergency care immediately.</li>
                    <li><strong>Smoking Cessation:</strong> If you currently smoke, stopping immediately is the most critical step you can take right now.</li>
                    <li><strong>Air Quality:</strong> Ensure excellent indoor air quality. Use HEPA air purifiers if possible.</li>
                    <li><strong>Nutrition:</strong> Focus on foods that are easy to swallow if you experience any throat discomfort or related symptoms.</li>
                </ul>
            `;
            break;
        case 'normal':
            remediesText = `
                <p><strong>No immediate signs of carcinoma detected.</strong></p>
                <ul>
                    <li><strong>Preventative Care:</strong> Continue to avoid smoking and minimize exposure to occupational lung hazards (radon, asbestos).</li>
                    <li><strong>Stay Active:</strong> Regular cardiovascular exercise helps maintain lung capacity and overall health.</li>
                    <li><strong>Monitor Symptoms:</strong> Regardless of this result, if you have a persistent cough, chest pain, or shortness of breath, consult a doctor.</li>
                </ul>
            `;
            break;
        default:
            remediesText = `<p>Consult a medical professional for personalized guidelines.</p>`;
    }

    remediesContent.innerHTML = remediesText;
}

// ═══════════════════════════════════════════════════
//  Explainability
// ═══════════════════════════════════════════════════

gradcamBtn.addEventListener('click', async () => {
    if (!explainFile) return;

    showLoading('Generating Grad-CAM heatmap…');
    try {
        const formData = new FormData();
        formData.append('file', explainFile);
        formData.append('model_name', explainModelSelect.value);

        const resp = await fetch(`${API_BASE}/api/explain/gradcam`, {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        $('#gradcam-placeholder').classList.add('hidden');
        const result = $('#gradcam-result');
        result.classList.remove('hidden');
        $('#gradcam-image').src = `data:image/png;base64,${data.heatmap_base64}`;
    } catch (err) {
        console.error('Grad-CAM error:', err);
        alert('Grad-CAM failed. Check console for details.');
    } finally {
        hideLoading();
    }
});

limeBtn.addEventListener('click', async () => {
    if (!explainFile) return;

    showLoading('Generating LIME explanation… (this may take a moment)');
    try {
        const formData = new FormData();
        formData.append('file', explainFile);
        formData.append('model_name', explainModelSelect.value);

        const resp = await fetch(`${API_BASE}/api/explain/lime`, {
            method: 'POST',
            body: formData,
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        $('#lime-placeholder').classList.add('hidden');
        const result = $('#lime-result');
        result.classList.remove('hidden');
        $('#lime-image').src = `data:image/png;base64,${data.lime_base64}`;
    } catch (err) {
        console.error('LIME error:', err);
        alert('LIME failed. Check console for details.');
    } finally {
        hideLoading();
    }
});

// ═══════════════════════════════════════════════════
//  Dashboard
// ═══════════════════════════════════════════════════

async function loadDashboardData() {
    await Promise.all([
        loadHealthInfo(),
        loadModelInfo(),
        loadMetrics(),
        loadMLflowRuns(),
    ]);
}

async function loadHealthInfo() {
    try {
        const resp = await fetch(`${API_BASE}/api/health`);
        const data = await resp.json();
        $('#sys-status').textContent = data.status;
        $('#sys-device').textContent = data.device;
        $('#sys-models').textContent = data.models_loaded.join(', ') || 'None';
    } catch {
        $('#sys-status').textContent = 'Offline';
    }
}

async function loadModelInfo() {
    try {
        const resp = await fetch(`${API_BASE}/api/models`);
        const data = await resp.json();
        const container = $('#model-cards-container');
        container.innerHTML = '';

        data.models.forEach(m => {
            const el = document.createElement('div');
            el.className = 'model-card-item';
            el.innerHTML = `
                <div>
                    <div class="model-card-name">${m.name}</div>
                    <div class="model-card-detail">${m.params_M}M params</div>
                </div>
                <span class="model-status-badge ${m.weights_available ? 'ready' : 'no-weights'}">
                    ${m.weights_available ? '✓ Weights' : '⚠ No Weights'}
                </span>
            `;
            container.appendChild(el);
        });
    } catch {
        $('#model-cards-container').innerHTML = '<p class="placeholder-text">Failed to load</p>';
    }
}

async function loadMetrics() {
    try {
        const resp = await fetch(`${API_BASE}/api/metrics`);
        const data = await resp.json();
        const wrapper = $('#metrics-table-wrapper');

        if (!data.metrics || data.metrics.length === 0) {
            wrapper.innerHTML = `<p class="placeholder-text">${data.message || 'No metrics available.'}</p>`;
            return;
        }

        const cols = Object.keys(data.metrics[0]);
        let html = '<table class="data-table"><thead><tr>';
        cols.forEach(c => { html += `<th>${c}</th>`; });
        html += '</tr></thead><tbody>';

        data.metrics.forEach(row => {
            html += '<tr>';
            cols.forEach(c => {
                const val = row[c];
                const formatted = typeof val === 'number' ? val.toFixed(4) : val;
                html += `<td class="metric-value">${formatted}</td>`;
            });
            html += '</tr>';
        });

        html += '</tbody></table>';
        wrapper.innerHTML = html;
    } catch {
        $('#metrics-table-wrapper').innerHTML = '<p class="placeholder-text">Failed to load metrics.</p>';
    }
}

async function loadMLflowRuns() {
    try {
        const resp = await fetch(`${API_BASE}/api/mlflow/experiments`);
        const data = await resp.json();
        const wrapper = $('#mlflow-table-wrapper');

        if (!data.runs || data.runs.length === 0) {
            wrapper.innerHTML = `<p class="placeholder-text">${data.message || 'No MLflow runs found.'}</p>`;
            return;
        }

        // Pick interesting columns
        const displayCols = ['run_name', 'status', 'start_time', 'final_accuracy', 'final_f1', 'final_auc', 'param_model', 'param_epochs'];
        const availableCols = displayCols.filter(c =>
            data.runs.some(r => r[c] !== undefined && r[c] !== null)
        );

        if (availableCols.length === 0) {
            // Fallback: show all keys
            const allKeys = [...new Set(data.runs.flatMap(r => Object.keys(r)))].slice(0, 10);
            availableCols.push(...allKeys);
        }

        let html = '<table class="data-table"><thead><tr>';
        availableCols.forEach(c => {
            html += `<th>${c.replace('param_', '').replace('final_', '')}</th>`;
        });
        html += '</tr></thead><tbody>';

        data.runs.forEach((row, i) => {
            html += `<tr style="animation: slideUp 0.3s ease forwards; opacity: 0; animation-delay: ${i * 0.05}s">`;
            availableCols.forEach(c => {
                let val = row[c] ?? '—';
                if (typeof val === 'number') val = val.toFixed(4);
                if (typeof val === 'string' && val.length > 24) val = val.slice(0, 24) + '…';
                html += `<td class="metric-value">${val}</td>`;
            });
            html += '</tr>';
        });

        html += '</tbody></table>';
        wrapper.innerHTML = html;
    } catch {
        $('#mlflow-table-wrapper').innerHTML = '<p class="placeholder-text">Failed to load MLflow data.</p>';
    }
}

// Refresh buttons
$('#refresh-metrics-btn')?.addEventListener('click', loadMetrics);
$('#refresh-mlflow-btn')?.addEventListener('click', loadMLflowRuns);

// ═══════════════════════════════════════════════════
//  Loading Overlay
// ═══════════════════════════════════════════════════

function showLoading(text = 'Processing…') {
    loaderText.textContent = text;
    loadingOverlay.classList.remove('hidden');
}

function hideLoading() {
    loadingOverlay.classList.add('hidden');
}

// ═══════════════════════════════════════════════════
//  API Health Check (on load)
// ═══════════════════════════════════════════════════

async function checkAPIHealth() {
    const dot = apiStatus.querySelector('.status-dot');
    const text = apiStatus.querySelector('.status-text');

    try {
        const resp = await fetch(`${API_BASE}/api/health`);
        if (resp.ok) {
            const data = await resp.json();
            dot.className = 'status-dot connected';
            text.textContent = `Connected · ${data.device}`;
        } else {
            throw new Error();
        }
    } catch {
        dot.className = 'status-dot error';
        text.textContent = 'Disconnected';
    }
}

// Init
checkAPIHealth();
setInterval(checkAPIHealth, 30000); // Re-check every 30s
