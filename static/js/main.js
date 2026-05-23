/* ==========================================================================
   MAIN.JS - DIABETES PREDICTION FRONTEND LOGIC (PARTICLES & INTERACTION)
   ========================================================================== */

// =============================================
// PARTICLES BACKGROUND
// =============================================
(function() {
    const canvas = document.getElementById('particles-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let particles = [];
    const PARTICLE_COUNT = 60;

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }
    window.addEventListener('resize', resize);
    resize();

    class Particle {
        constructor() {
            this.reset();
        }
        reset() {
            this.x = Math.random() * canvas.width;
            this.y = Math.random() * canvas.height;
            this.vx = (Math.random() - 0.5) * 0.3;
            this.vy = (Math.random() - 0.5) * 0.3;
            this.radius = Math.random() * 1.5 + 0.5;
            this.opacity = Math.random() * 0.3 + 0.05;
        }
        update() {
            this.x += this.vx;
            this.y += this.vy;
            if (this.x < 0 || this.x > canvas.width) this.vx *= -1;
            if (this.y < 0 || this.y > canvas.height) this.vy *= -1;
        }
        draw() {
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(56, 189, 248, ${this.opacity})`;
            ctx.fill();
        }
    }

    for (let i = 0; i < PARTICLE_COUNT; i++) {
        particles.push(new Particle());
    }

    function drawLines() {
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 150) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.strokeStyle = `rgba(56, 189, 248, ${0.03 * (1 - dist / 150)})`;
                    ctx.lineWidth = 0.5;
                    ctx.stroke();
                }
            }
        }
    }

    function animate() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach(p => { p.update(); p.draw(); });
        drawLines();
        requestAnimationFrame(animate);
    }
    animate();
})();

// =============================================
// NAVIGATION
// =============================================
function showPage(id) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-tab, .mob-tab').forEach(t => t.classList.remove('active'));
    
    const pageEl = document.getElementById('page-' + id);
    if (pageEl) pageEl.classList.add('active');
    
    const dt = document.getElementById('tab-' + id);
    const dm = document.getElementById('mob-' + id);
    if (dt) dt.classList.add('active');
    if (dm) dm.classList.add('active');
    
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

window.addEventListener('scroll', () => {
    const nav = document.getElementById('navbar');
    if (nav) {
        nav.classList.toggle('scrolled', window.scrollY > 30);
    }
});

// =============================================
// FORM HELPERS
// =============================================
function loadSample() {
    const vals = { 
        pregnancies: 3, 
        glucose: 148, 
        bloodPressure: 72, 
        skinThickness: 35, 
        insulin: 150, 
        bmi: 33.6, 
        dpf: 0.627, 
        age: 50 
    };
    for (const [k, v] of Object.entries(vals)) {
        const el = document.getElementById(k);
        if (el) {
            el.value = v;
            el.style.borderColor = 'var(--accent-4)';
            el.style.boxShadow = '0 0 0 3px rgba(56,189,248,0.1)';
            setTimeout(() => { 
                el.style.borderColor = ''; 
                el.style.boxShadow = ''; 
            }, 1200);
        }
    }
}

function resetAll() {
    const form = document.getElementById('predict-form');
    if (form) form.reset();
    
    const resultArea = document.getElementById('result-area');
    if (resultArea) {
        resultArea.classList.remove('show');
        resultArea.style.display = 'none';
    }
}

// =============================================
// PREDICTION SUBMISSION
// =============================================
const predictForm = document.getElementById('predict-form');
if (predictForm) {
    predictForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        const btn = document.getElementById('submit-btn');
        if (btn) btn.classList.add('loading');

        const payload = {
            pregnancies: document.getElementById('pregnancies').value,
            glucose: document.getElementById('glucose').value,
            bloodPressure: document.getElementById('bloodPressure').value,
            skinThickness: document.getElementById('skinThickness').value,
            insulin: document.getElementById('insulin').value,
            bmi: document.getElementById('bmi').value,
            dpf: document.getElementById('dpf').value,
            age: document.getElementById('age').value
        };

        try {
            const res = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.success) {
                renderResult(data);
            } else {
                alert('Prediksi gagal: ' + data.error);
            }
        } catch (err) {
            alert('Koneksi gagal. Pastikan server Flask Anda berjalan.');
            console.error(err);
        } finally {
            if (btn) btn.classList.remove('loading');
        }
    });
}

// =============================================
// RENDER RESULT
// =============================================
function renderResult(d) {
    const area = document.getElementById('result-area');
    if (!area) return;
    area.style.display = 'block';
    
    // Force reflow for re-triggering animations
    area.classList.remove('show');
    void area.offsetWidth;
    area.classList.add('show');

    setTimeout(() => area.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);

    const diabProb = d.probability.diabetes;
    const safeProb = d.probability.non_diabetes;
    const confidence = Math.max(diabProb, safeProb);

    // Ring gauge
    const ring = document.getElementById('ring-fill');
    if (ring) {
        const circumference = 2 * Math.PI * 70; // 439.82
        const offset = circumference - (confidence / 100) * circumference;
        ring.style.strokeDashoffset = circumference; // reset to 0
        ring.style.stroke = d.risk_color;
        setTimeout(() => { ring.style.strokeDashoffset = offset; }, 100);
    }

    const pctEl = document.getElementById('ring-pct');
    if (pctEl) {
        animateNumber(pctEl, 0, confidence, 1200, '%');
        pctEl.style.color = d.risk_color;
    }

    // Diagnosis text
    const diagEl = document.getElementById('res-diagnosis');
    if (diagEl) {
        diagEl.textContent = d.label;
        diagEl.style.color = d.risk_color;
    }

    // Risk badge
    const badgeWrap = document.getElementById('res-badge-wrap');
    if (badgeWrap) {
        const badgeClass = d.risk_level === 'Rendah' ? 'low' : d.risk_level === 'Sedang' ? 'medium' : 'high';
        const badgeIcon = d.risk_level === 'Rendah' ? 'fa-shield-heart' : d.risk_level === 'Sedang' ? 'fa-triangle-exclamation' : 'fa-circle-exclamation';
        badgeWrap.innerHTML = `<span class="result-risk-badge ${badgeClass}"><i class="fas ${badgeIcon}"></i> Risiko ${d.risk_level}</span>`;
    }

    // Probability comparison
    const probSafeEl = document.getElementById('prob-safe');
    const probRiskEl = document.getElementById('prob-risk');
    if (probSafeEl) probSafeEl.textContent = safeProb.toFixed(1) + '%';
    if (probRiskEl) probRiskEl.textContent = diabProb.toFixed(1) + '%';

    // Metric chips
    const mcConfEl = document.getElementById('mc-confidence');
    if (mcConfEl) mcConfEl.textContent = confidence.toFixed(1) + '%';
    
    const mcRiskEl = document.getElementById('mc-risk');
    if (mcRiskEl) {
        mcRiskEl.textContent = d.risk_level;
        mcRiskEl.style.color = d.risk_color;
    }

    // Suggestions
    const sugList = document.getElementById('sug-list');
    if (sugList) {
        sugList.innerHTML = '';
        d.suggestions.forEach((s, i) => {
            const icon = s.startsWith('✅') ? '✅' : s.startsWith('ℹ️') ? 'ℹ️' : '⚠️';
            const text = s.replace(/^[⚠️✅ℹ️]\s*/, '');
            const div = document.createElement('div');
            div.className = 'sug-item';
            div.style.animationDelay = i * 0.08 + 's';
            div.innerHTML = `<span class="sug-item-icon">${icon}</span><span>${text}</span>`;
            sugList.appendChild(div);
        });
    }

    // Feature importance
    const featList = document.getElementById('feat-list');
    if (featList) {
        featList.innerHTML = '';
        const entries = Object.entries(d.feature_importance);
        const maxVal = Math.max(...entries.map(e => e[1]));
        const colors = ['c1', 'c2', 'c3'];

        entries.forEach(([name, val], i) => {
            const pct = (val / maxVal) * 100;
            const colorClass = colors[i % 3];
            const row = document.createElement('div');
            row.className = 'feat-row';
            row.innerHTML = `
                <div class="feat-row-top">
                    <span class="feat-name">${name}</span>
                    <span class="feat-val">${(val * 100).toFixed(1)}%</span>
                </div>
                <div class="feat-track">
                    <div class="feat-fill ${colorClass}" id="fb-${i}"></div>
                </div>`;
            featList.appendChild(row);
            setTimeout(() => { 
                const fillEl = document.getElementById('fb-' + i);
                if (fillEl) fillEl.style.width = pct + '%'; 
            }, 400 + i * 80);
        });
    }
}

// Animate number counting
function animateNumber(el, from, to, duration, suffix) {
    const start = performance.now();
    function step(now) {
        const progress = Math.min((now - start) / duration, 1);
        const ease = 1 - Math.pow(1 - progress, 3); // ease-out cubic
        const current = from + (to - from) * ease;
        el.textContent = current.toFixed(1) + (suffix || '');
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}
