document.addEventListener('DOMContentLoaded', () => {
  const results = document.getElementById('results');
  const fetchBtn = document.getElementById('fetchBtn');
  if (fetchBtn) fetchBtn.addEventListener('click', () => fetchAndClassify(results));
});

function renderResult(item, idx) {
  const isSpam = (item.final_prediction || '').toLowerCase() === 'spam';
  const badge = isSpam ? `<span class="badge badge-warn">SPAM</span>` : `<span class="badge badge-ok">NOT SPAM</span>`;
  const preview = escapeHtml((item.email_text_preview || '').trim()) || '(No content)';
  const sender = escapeHtml(item.sender || 'Unknown Sender');
  const date = escapeHtml(item.date || 'Unknown Date');
  const subject = escapeHtml(item.subject || 'No Subject');
  
  // Get all probabilities
  const lstmProb = typeof item.lstm_spam_probability === 'number' ? item.lstm_spam_probability : 0;
  const nbProb = typeof item.naive_bayes_probability === 'number' ? item.naive_bayes_probability : 0;
  const rfProb = typeof item.random_forest_probability === 'number' ? item.random_forest_probability : 0;
  const metaProb = typeof item.meta_model_probability === 'number' ? item.meta_model_probability : 0;
  
  return `
    <article class="result-card">
      <div class="email-header">
        <h3>Email #${idx + 1} • ${badge}</h3>
        <div class="email-meta">
          <div><strong>From:</strong> ${sender}</div>
          <div><strong>Date:</strong> ${date}</div>
          <div><strong>Subject:</strong> ${subject}</div>
        </div>
      </div>
      
      <div class="probability-section">
        <div class="probability-title">Individual Model Probabilities</div>
        ${renderProbabilityBar('LSTM', lstmProb, 'lstm')}
        ${renderProbabilityBar('Naive Bayes', nbProb, 'naive-bayes')}
        ${renderProbabilityBar('Random Forest', rfProb, 'random-forest')}
      </div>
      
      <div class="probability-section meta-model-section">
        <div class="probability-title">Meta Model (Final) Probability</div>
        ${renderProbabilityBar('Meta Model', metaProb, 'meta-model')}
      </div>
      
      <div class="email-content">
        <pre>${preview}</pre>
      </div>
    </article>
  `;
}

function renderProbabilityBar(label, probability, className) {
  const percentage = (probability * 100).toFixed(1);
  const width = Math.min(100, Math.max(0, probability * 100));
  
  return `
    <div class="probability-bar-container">
      <div class="probability-label">${label}</div>
      <div class="probability-bar">
        <div class="probability-fill ${className}" style="width: ${width}%"></div>
      </div>
      <div class="probability-value">${percentage}%</div>
    </div>
  `;
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;','\'':'&#39;'}[c]));
}

async function fetchAndClassify(results) {
  results.innerHTML = '<div class="muted">Fetching and classifying latest 12 emails… <span class="spinner"></span></div>';
  try {
    const res = await fetch('/fetch_and_classify');
    if (!res.ok) throw new Error('not ok');
    const data = await res.json();
    if (!Array.isArray(data) || data.length === 0) {
      results.innerHTML = '<div class="muted">No emails found.</div>';
      return;
    }
    results.innerHTML = data.map((item, idx) => renderResult(item, idx)).join('');
  } catch (e) {
    results.innerHTML = '<div class="muted">Failed to fetch/classify emails. Please try again.</div>';
  }
}