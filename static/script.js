const modeVal = document.getElementById('mode-val');
const lockVal = document.getElementById('lock-val');
const fpsVal = document.getElementById('fps-val');
const logContainer = document.getElementById('log-container');

const switchModeBtn = document.getElementById('switch-mode-btn');
const toggleLockBtn = document.getElementById('toggle-lock-btn');

function addLog(message) {
    const p = document.createElement('p');
    p.className = 'log-entry';
    const now = new Date();
    const timeStr = now.getHours().toString().padStart(2, '0') + ":" + 
                    now.getMinutes().toString().padStart(2, '0') + ":" + 
                    now.getSeconds().toString().padStart(2, '0');
    p.textContent = `> [${timeStr}] ${message}`;
    logContainer.prepend(p);
}

switchModeBtn.addEventListener('click', async () => {
    const response = await fetch('/switch_mode', { method: 'POST' });
    const data = await response.json();
    modeVal.textContent = data.mode;
    addLog(`Sensor Array Switched to ${data.mode}`);
});

toggleLockBtn.addEventListener('click', async () => {
    const response = await fetch('/toggle_lock', { method: 'POST' });
    const data = await response.json();
    lockVal.textContent = data.auto_lock ? 'ACTIVE' : 'INACTIVE';
    addLog(`Target Acquisition ${data.auto_lock ? 'ENABLED' : 'DISABLED'}`);
});

// Poll status
setInterval(async () => {
    try {
        const response = await fetch('/status');
        const data = await response.json();
        
        modeVal.textContent = data.mode;
        lockVal.textContent = data.auto_lock ? 'ACTIVE' : 'INACTIVE';
        fpsVal.textContent = data.fps;
    } catch (e) {
        console.error("Link to System Lost", e);
    }
}, 1000);