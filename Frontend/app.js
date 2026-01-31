// app.js
// Complete frontend logic with ML-backed fraud checking.
// Drop into your project (index.html should include this script).

/* ------------------ App State ------------------ */
let currentUser = null;
let currentRole = null;

// Demo user state (in-memory). In real system this is server-side.
const users = {
  alice: { balance: 250000, tx: [], lastFingerprint: null } // balance in rupees
};

// Alerts recorded for admin
const fraudAlerts = [];

// Limits and constants (tweak as needed)
const MAX_TX_AMOUNT = 200000;      // per-transaction cap
const DAILY_LIMIT = 500000;        // per-day cumulative cap
const MIN_BALANCE = 0;             // do not allow balance below this
let transferInProgress = false;    // transfer lock to prevent double submits

// Backend ML service URL (adjust if you deploy elsewhere)
const API_URL = 'http://localhost:5000/api/predict';

/* ------------------ VIEW & NAV ------------------ */
const views = document.querySelectorAll('.view');
const navLinks = document.querySelectorAll('.nav-link');

function showView(id) {
  views.forEach(v => v.classList.remove('visible'));
  const el = document.getElementById(id);
  if (el) el.classList.add('visible');
}

document.getElementById('home-link').addEventListener('click', (e) => {
  e.preventDefault();
  showView('home-view');
});

navLinks.forEach(link => {
  link.addEventListener('click', (e) => {
    e.preventDefault();
    const view = link.dataset.view;
    if (!view) return;

    // Protect auth-only views
    if (link.classList.contains('auth-user') && currentRole !== 'user') return;
    if (link.classList.contains('auth-admin') && currentRole !== 'admin') return;

    showView(view);
  });
});

function updateNav() {
  document.querySelectorAll('.auth-user').forEach(el => el.style.display = (currentRole === 'user') ? 'inline' : 'none');
  document.querySelectorAll('.auth-admin').forEach(el => el.style.display = (currentRole === 'admin') ? 'inline' : 'none');
  document.querySelectorAll('.auth-any').forEach(el => el.style.display = currentUser ? 'inline' : 'none');
  const loginNav = document.getElementById('login-nav');
  if (loginNav) loginNav.style.display = currentUser ? 'none' : 'inline';
}

/* ------------------ LOGIN ------------------ */
document.getElementById('demo-user').addEventListener('click', () => {
  document.getElementById('login-username').value = 'alice';
  document.getElementById('login-password').value = 'password';
  document.getElementById('login-role').value = 'user';
});

document.getElementById('login-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const username = (document.getElementById('login-username').value || '').trim().toLowerCase();
  const role = document.getElementById('login-role').value;

  if (!username) return alert('Please enter a user id.');

  // initialize demo account if absent
  if (!users[username]) users[username] = { balance: 50000, tx: [], lastFingerprint: null };

  currentUser = username;
  currentRole = role;

  if (currentRole === 'user') {
    refreshDashboard();
    showView('dashboard-view');
  } else {
    renderFraudTable();
    showView('admin-view');
  }

  updateNav();
});

/* ------------------ LOGOUT ------------------ */
document.getElementById('logout-btn').addEventListener('click', (e) => {
  e.preventDefault();
  currentUser = null;
  currentRole = null;
  updateNav();
  showView('home-view');
});

/* ------------------ TRANSFER ------------------ */
const transferForm = document.getElementById('transfer-form');
const transferSubmitBtn = document.getElementById('transfer-submit');
const transferCancelBtn = document.getElementById('transfer-cancel');

transferCancelBtn.addEventListener('click', (e) => {
  e.preventDefault();
  // simple cancel -> go to dashboard or home
  if (currentUser && currentRole === 'user') showView('dashboard-view'); else showView('home-view');
});

transferForm.addEventListener('submit', async (e) => {
  e.preventDefault();

  if (!currentUser || currentRole !== 'user') {
    return alert('Please login as a customer to transfer funds.');
  }

  if (transferInProgress) return; // prevent double submit
  transferInProgress = true;
  transferSubmitBtn.disabled = true;

  try {
    // collect and sanitize inputs
    const amtRaw = document.getElementById('tx-amount').value;
    const amt = Number(amtRaw);
    const name = (document.getElementById('beneficiary-name').value || '').trim();
    const acct = (document.getElementById('beneficiary-account').value || '').trim();

    // BASIC VALIDATION (always first)
    if (!name || !acct) {
      alert('Please provide beneficiary name and account number.');
      return;
    }
    if (!Number.isFinite(amt) || amt <= 0) {
      alert('Please enter a valid positive amount.');
      return;
    }
    if (amt > MAX_TX_AMOUNT) {
      alert(`This amount exceeds the per-transaction limit of ₹ ${MAX_TX_AMOUNT.toLocaleString()}.`);
      return;
    }

    // DAILY LIMIT CHECK (sum of today's successful transfers)
    const todaySum = sumTodayTransfers(currentUser);
    if (todaySum + amt > DAILY_LIMIT) {
      alert('This transfer would exceed the daily transfer limit. Reduce amount or try tomorrow.');
      return;
    }

    // SUFFICIENT BALANCE CHECK (no overdraft)
    const currentBalance = users[currentUser].balance;
    if (amt > (currentBalance - MIN_BALANCE)) {
      alert('Insufficient balance for this transfer.');
      return;
    }

    // DUPLICATE SUBMISSION GUARD (fingerprint simple)
    const fingerprint = `${currentUser}|${name}|${acct}|${amt}`;
    if (users[currentUser].lastFingerprint === fingerprint) {
      alert('This transfer looks like a duplicate. If you did not intend to submit twice, please check your transactions.');
      return;
    }

    // FRAUD SCORING (run after hard validation)
    // Compute features for both local heuristics and server model
    const sds = computeSDS(amt, estimateTypicalAmount(currentUser), estimateMAD(currentUser));
    const vs = computeVS(estimateDeltaMinutes(currentUser), estimateMedianDelta(currentUser));
    const gas = computeGAS(19.07, 72.87, 19.07, 72.87, 15); // demo static (replace with real coords if available)
    const score = combineFraudScore(sds, vs, gas);

    // Local extreme-risk immediate-block (fast UX)
    if (score >= 0.95) {
      // very high local risk: block without contacting server
      const alertRecord = {
        time: new Date().toLocaleString(),
        user: currentUser,
        beneficiary: name,
        account: acct,
        amount: amt,
        score: score.toFixed(3)
      };
      fraudAlerts.unshift(alertRecord);
      renderFraudTable();
      users[currentUser].tx.unshift({
        date: new Date().toLocaleString(),
        desc: `BLOCKED -> ${escapeHtml(name)}`,
        amt: amt,
        status: 'BLOCKED'
      });
      alert('Transaction blocked by local risk controls (extreme risk).');
      refreshDashboard();
      users[currentUser].lastFingerprint = fingerprint;
      return;
    }

    // Build payload for ML server: send the features your model expects
    const payload = {
      user_id: currentUser, // optional for logging only (server should not store raw PII)
      features: {
        amount: amt,
        time_since_last_transaction: estimateDeltaMinutes(currentUser),
        spending_deviation_score: sds,
        velocity_score: vs,
        geo_anomaly_score: gas
      }
    };

    // Call backend ML API (authoritative decision)
    let mlResult = null;
    try {
      const resp = await fetch(API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!resp.ok) {
        // server returned an error (500 or other)
        const err = await resp.json().catch(() => ({}));
        console.error('Predict API error', err);
        alert('Risk service temporarily unavailable. Please try again later.');
        return;
      }

      mlResult = await resp.json();
    } catch (err) {
      console.error('Predict call failed', err);
      alert('Could not contact risk service. Please try again later.');
      return;
    }

    // Interpret ML result
    const prob = Number(mlResult.probability || 0);
    const isFraud = Boolean(mlResult.is_fraud);

    if (isFraud) {
      // Block and record alert
      const alertRecord = {
        time: new Date().toLocaleString(),
        user: currentUser,
        beneficiary: name,
        account: acct,
        amount: amt,
        score: (prob).toFixed(3)
      };
      fraudAlerts.unshift(alertRecord);
      renderFraudTable();
      users[currentUser].tx.unshift({
        date: new Date().toLocaleString(),
        desc: `BLOCKED -> ${escapeHtml(name)}`,
        amt: amt,
        status: 'BLOCKED'
      });
      alert('Transaction blocked by risk controls. Our team will review.');
      refreshDashboard();
      users[currentUser].lastFingerprint = fingerprint;
      return;
    }

    // PASS: commit transaction locally (simulate as single atomic step)
    const newTx = {
      date: new Date().toLocaleString(),
      desc: escapeHtml(name),
      amt: amt,
      status: 'SUCCESS'
    };
    const newBalance = users[currentUser].balance - amt;

    // commit atomically by replacing user object
    users[currentUser] = {
      ...users[currentUser],
      balance: newBalance,
      tx: [newTx, ...users[currentUser].tx],
      lastFingerprint: fingerprint
    };

    refreshDashboard();
    showView('dashboard-view');
    alert('Transfer completed successfully.');

  } catch (err) {
    console.error('Transfer error', err);
    alert('An error occurred while processing the transfer. Please try again.');
  } finally {
    transferInProgress = false;
    transferSubmitBtn.disabled = false;
  }
});

/* ------------------ RENDER & HELPERS ------------------ */
function refreshDashboard() {
  const balanceEl = document.getElementById('user-balance');
  if (!balanceEl || !currentUser) return;
  balanceEl.textContent = format(users[currentUser].balance);

  const tb = document.querySelector('#tx-table tbody');
  if (!tb) return;
  tb.innerHTML = '';
  users[currentUser].tx.slice(0, 10).forEach(t => {
    tb.insertAdjacentHTML('beforeend', `<tr>
      <td>${t.date}</td>
      <td>${t.desc}</td>
      <td class="right">${format(t.amt)}</td>
      <td class="right">${t.status || 'SUCCESS'}</td>
    </tr>`);
  });
}

function renderFraudTable() {
  const tb = document.querySelector('#fraud-table tbody');
  if (!tb) return;
  tb.innerHTML = '';
  fraudAlerts.forEach(a => {
    tb.insertAdjacentHTML('beforeend', `<tr>
      <td>${a.time}</td>
      <td>${escapeHtml(a.user)}</td>
      <td>${escapeHtml(a.beneficiary)}</td>
      <td class="right">${format(a.amount)}</td>
      <td class="right">${a.score}</td>
    </tr>`);
  });
}

function sumTodayTransfers(user) {
  if (!users[user]) return 0;
  const start = new Date();
  start.setHours(0,0,0,0);
  return users[user].tx.reduce((sum, t) => {
    try {
      const td = new Date(t.date);
      if (td >= start && t.status === 'SUCCESS') return sum + (Number(t.amt) || 0);
    } catch(e) {}
    return sum;
  }, 0);
}

function format(x) { return '₹ ' + Number(x).toLocaleString('en-IN', { minimumFractionDigits: 2 }); }
function clamp01(x) { return Math.max(0, Math.min(1, x)); }
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]) ); }

/* ------------------ FRAUD MATH (kept as originally designed) ------------------ */
function computeSDS(x, xTilde, MAD) {
  const c = 1.4826, eps = 1e-6, tau = 2.0;
  const z = (x - xTilde) / (c * (MAD || 0) + eps);
  return clamp01(1 - Math.exp(-Math.abs(z) / tau));
}

function computeVS(deltaTMinutes, Tmedian) {
  const eps = 1e-3, k = 1.5;
  const v = Tmedian / (deltaTMinutes + eps);
  return clamp01(1 - Math.exp(-Math.max(0, v - 1) / k));
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const r = x => x * Math.PI / 180;
  const dLat = r(lat2 - lat1);
  const dLon = r(lon2 - lon1);
  const A = Math.sin(dLat/2)**2 + Math.cos(r(lat1)) * Math.cos(r(lat2)) * Math.sin(dLon/2)**2;
  return 2 * R * Math.atan2(Math.sqrt(A), Math.sqrt(1-A));
}

function computeGAS(lat, lon, cLat, cLon, r) {
  const d = haversineKm(lat, lon, cLat, cLon);
  return clamp01(1 - Math.exp(-d / (2 * (r + 1e-3))));
}

function combineFraudScore(a,b,c) {
  return clamp01(0.4*a + 0.3*b + 0.3*c);
}

/* ------------------ Small estimators used to derive heuristic inputs --------------- */
/* These are simple, client-side approximations so frontend can compute heuristic features.
   In a real deployment you'd compute canonical values server-side from the training dataset. */

function estimateTypicalAmount(user) {
  // median of recent successful tx amounts for this user, fallback to 3000
  if (!users[user] || !users[user].tx || users[user].tx.length === 0) return 3000;
  const vals = users[user].tx.filter(t=>t.status==='SUCCESS').slice(0,200).map(t=>Number(t.amt)||0);
  if (vals.length === 0) return 3000;
  vals.sort((a,b)=>a-b);
  return vals[Math.floor(vals.length/2)];
}

function estimateMAD(user) {
  if (!users[user] || !users[user].tx || users[user].tx.length === 0) return 800;
  const vals = users[user].tx.filter(t=>t.status==='SUCCESS').slice(0,200).map(t=>Number(t.amt)||0);
  if (vals.length === 0) return 800;
  const med = estimateTypicalAmount(user);
  const deviations = vals.map(v=>Math.abs(v - med));
  deviations.sort((a,b)=>a-b);
  return deviations[Math.floor(deviations.length/2)] || 800;
}

function estimateDeltaMinutes(user) {
  // time since last successful txn for this user in minutes
  if (!users[user] || !users[user].tx || users[user].tx.length === 0) return 24*60; // 1 day
  const last = users[user].tx.find(t=>t.status==='SUCCESS');
  if (!last) return 24*60;
  try {
    const d = new Date(last.date);
    const diff = (Date.now() - d.getTime()) / (1000*60);
    return Math.max(1, Math.floor(diff));
  } catch(e) {
    return 24*60;
  }
}

function estimateMedianDelta(user) {
  // approximate median inter-transaction time (fallback 12 hours)
  return 720;
}

/* ------------------ INIT ------------------ */
updateNav();
showView('home-view');
