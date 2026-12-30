const API_URL = "http://localhost:5000/predict";
const IS_LOCAL_HOST = ["localhost", "127.0.0.1"].includes(window.location.hostname);

function predictLocally(inputData) {
    const model = window.IRIS_MODEL_DATA;
    if (!model) {
        throw new Error("Local model data is not available.");
    }

    const raw = [
        inputData.sepal_length,
        inputData.sepal_width,
        inputData.petal_length,
        inputData.petal_width
    ];
    const scaled = raw.map((val, i) => (val - model.mean[i]) / model.scale[i]);

    const distances = model.fit_X.map((row, idx) => {
        let sumSq = 0;
        for (let i = 0; i < 4; i++) {
            const diff = scaled[i] - row[i];
            sumSq += diff * diff;
        }
        return { dist: sumSq, label: model.fit_y[idx] };
    });

    distances.sort((a, b) => a.dist - b.dist);

    const k = model.k || 5;
    const votes = [0, 0, 0];
    for (let i = 0; i < k; i++) {
        votes[distances[i].label] += 1;
    }

    let bestClass = 0;
    for (let c = 1; c < votes.length; c++) {
        if (votes[c] > votes[bestClass]) {
            bestClass = c;
        }
    }

    const probabilities = {};
    model.classes.forEach((label, idx) => {
        probabilities[label] = Math.round((votes[idx] / k) * 10000) / 100;
    });

    const prediction = model.classes[bestClass];
    const speciesKey = prediction.toLowerCase().replace("iris ", "").trim();

    return {
        prediction,
        species_key: speciesKey,
        probabilities,
        confidence: Math.round((votes[bestClass] / k) * 10000) / 100,
        source: "browser"
    };
}

const PRESETS = {
    setosa: {
        sepal_length: 5.1,
        sepal_width: 3.5,
        petal_length: 1.4,
        petal_width: 0.2
    },
    versicolor: {
        sepal_length: 6.0,
        sepal_width: 2.9,
        petal_length: 4.5,
        petal_width: 1.5
    },
    virginica: {
        sepal_length: 6.9,
        sepal_width: 3.1,
        petal_length: 5.4,
        petal_width: 2.1
    }
};

const SPECIES_INFO = {
    setosa: {
        label: "Iris Setosa",
        color: "#586ba4",
        scale: 0.72,
        badge: "Distinctly compact petals",
        description: "Easily recognized by its short, slender petals and proportionally broad sepals."
    },
    versicolor: {
        label: "Iris Versicolor",
        color: "#7b5391",
        scale: 0.90,
        badge: "Balanced mid-size proportions",
        description: "Occupies the middle range across both sepal and petal measurements."
    },
    virginica: {
        label: "Iris Virginica",
        color: "#2f6b55",
        scale: 1.06,
        badge: "Long, wide petals & sepals",
        description: "The largest of the three species, marked by elongated petals and wider petal tips."
    }
};

const FIELDS = ["sepal_length", "sepal_width", "petal_length", "petal_width"];

function buildFlowerSvg(speciesKey) {
    const info = SPECIES_INFO[speciesKey] || SPECIES_INFO.setosa;
    return `
        <svg viewBox="0 0 120 110" width="84" height="78" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
            <g transform="translate(60,58) scale(${info.scale})">
                <path d="M0,0 C-10,-20 -12,-42 0,-48 C12,-42 10,-20 0,0 Z" fill="${info.color}" fill-opacity="0.88"/>
                <path d="M0,0 C-24,-10 -40,-24 -36,-34 C-24,-34 -10,-16 0,0 Z" fill="${info.color}" fill-opacity="0.58"/>
                <path d="M0,0 C24,-10 40,-24 36,-34 C24,-34 10,-16 0,0 Z" fill="${info.color}" fill-opacity="0.58"/>
                <path d="M0,2 C-18,6 -36,18 -30,28 C-18,30 -6,16 0,2 Z" fill="#35684e" fill-opacity="0.45"/>
                <path d="M0,2 C18,6 36,18 30,28 C18,30 6,16 0,2 Z" fill="#35684e" fill-opacity="0.45"/>
                <path d="M0,4 C-2,20 -1,36 0,46" stroke="#2c5840" stroke-width="3" stroke-linecap="round" fill="none"/>
                <circle cx="0" cy="-2" r="4" fill="#f3d98b"/>
            </g>
        </svg>
    `;
}

function paintRangeTrack(rangeEl) {
    const min = Number(rangeEl.min);
    const max = Number(rangeEl.max);
    const val = Number(rangeEl.value);
    const clamped = Math.min(Math.max(val, min), max);
    const pct = ((clamped - min) / (max - min)) * 100;
    rangeEl.style.setProperty("--pct", `${pct}%`);
}

function setFieldValues(values, activePreset = null) {
    FIELDS.forEach((field) => {
        const numInput = document.getElementById(field);
        const rangeInput = document.getElementById(`${field}_range`);
        if (numInput && rangeInput && values[field] !== undefined) {
            numInput.value = Number(values[field]).toFixed(1);
            rangeInput.value = Number(values[field]);
            paintRangeTrack(rangeInput);
        }
    });

    document.querySelectorAll(".preset-pill").forEach((pill) => {
        pill.classList.toggle("active", pill.dataset.preset === activePreset);
    });
}

function clearPresetHighlight() {
    document.querySelectorAll(".preset-pill").forEach((pill) => {
        pill.classList.remove("active");
    });
}

function setResultIdle() {
    const result = document.getElementById("result");
    result.className = "result-panel result-idle";
    result.innerHTML = `
        <div class="result-empty">
            <div class="empty-emblem" aria-hidden="true">
                <svg viewBox="0 0 120 110" width="96" height="88" xmlns="http://www.w3.org/2000/svg">
                    <g transform="translate(60,58) scale(0.9)">
                        <path d="M0,0 C-10,-20 -12,-42 0,-48 C12,-42 10,-20 0,0 Z" fill="#568b5f" fill-opacity="0.72"/>
                        <path d="M0,0 C-24,-10 -40,-24 -36,-34 C-24,-34 -10,-16 0,0 Z" fill="#7b5391" fill-opacity="0.45"/>
                        <path d="M0,0 C24,-10 40,-24 36,-34 C24,-34 10,-16 0,0 Z" fill="#586ba4" fill-opacity="0.45"/>
                        <path d="M0,2 C-18,6 -36,18 -30,28 C-18,30 -6,16 0,2 Z" fill="#35684e" fill-opacity="0.38"/>
                        <path d="M0,2 C18,6 36,18 30,28 C18,30 6,16 0,2 Z" fill="#35684e" fill-opacity="0.38"/>
                        <path d="M0,4 C-2,20 -1,36 0,46" stroke="#2c5840" stroke-width="3" stroke-linecap="round" fill="none"/>
                        <circle cx="0" cy="-2" r="4" fill="#f3d98b"/>
                    </g>
                </svg>
            </div>
            <p class="eyebrow">Ready to Classify</p>
            <h3>Your prediction will appear here</h3>
            <p class="empty-note">
                Click <strong>Identify Flower</strong> or pick a specimen preset
                to inspect the predicted species and probability breakdown.
            </p>
        </div>
    `;
}

function renderPrediction(data, inputData) {
    const result = document.getElementById("result");
    const rawKey = (data.species_key || data.prediction || "").toLowerCase().replace("iris ", "").trim();
    const speciesKey = SPECIES_INFO[rawKey] ? rawKey : "setosa";
    const info = SPECIES_INFO[speciesKey];

    const confidenceText = typeof data.confidence === "number"
        ? ` · ${data.confidence.toFixed(1)}% confidence`
        : "";

    let probMarkup = "";
    if (data.probabilities && typeof data.probabilities === "object") {
        const entries = Object.entries(data.probabilities);
        const rows = entries.map(([label, pct]) => {
            const k = label.toLowerCase().replace("iris ", "").trim();
            const color = (SPECIES_INFO[k] && SPECIES_INFO[k].color) || info.color;
            const numericPct = Math.max(0, Math.min(100, Number(pct)));
            return `
                <div class="prob-row">
                    <div class="prob-meta">
                        <span>${label}</span>
                        <span>${numericPct.toFixed(1)}%</span>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" data-width="${Math.max(numericPct, 1.5)}" style="background:${color};"></div>
                    </div>
                </div>
            `;
        }).join("");

        probMarkup = `
            <div class="prob-section">
                <div class="prob-heading">Class Probabilities</div>
                ${rows}
            </div>
        `;
    }

    result.className = `result-panel result-species-${speciesKey}`;
    result.innerHTML = `
        <div class="result-top">
            <div>
                <div class="result-kicker" style="color:${info.color};">Predicted Species${confidenceText}</div>
                <div class="result-title">${data.prediction}</div>
                <span class="result-pill" style="color:${info.color};">${info.badge}</span>
            </div>
            <div>${buildFlowerSvg(speciesKey)}</div>
        </div>
        <p class="result-desc">${info.description}</p>
        ${probMarkup}
        <div class="result-echo">
            <span class="echo-chip">SL ${inputData.sepal_length.toFixed(1)} cm</span>
            <span class="echo-chip">SW ${inputData.sepal_width.toFixed(1)} cm</span>
            <span class="echo-chip">PL ${inputData.petal_length.toFixed(1)} cm</span>
            <span class="echo-chip">PW ${inputData.petal_width.toFixed(1)} cm</span>
        </div>
    `;

    // Animate probability bars on the next frame
    requestAnimationFrame(() => {
        result.querySelectorAll(".prob-fill").forEach((bar) => {
            bar.style.width = `${bar.dataset.width}%`;
        });
    });
}

async function predictFlower() {
    const result = document.getElementById("result");
    const predictBtn = document.getElementById("predict-btn");

    const values = FIELDS.map((id) => Number(document.getElementById(id).value));

    if (values.some((value) => !Number.isFinite(value) || value <= 0)) {
        result.className = "result-panel result-error";
        result.innerHTML = `
            <h3>Invalid Measurements</h3>
            <p>Please enter valid positive numbers (greater than 0 cm) for all four measurements.</p>
        `;
        return;
    }

    const inputData = {
        sepal_length: values[0],
        sepal_width: values[1],
        petal_length: values[2],
        petal_width: values[3]
    };

    predictBtn.disabled = true;
    result.className = "result-panel result-loading";
    result.innerHTML = `
        <div class="spinner" aria-hidden="true"></div>
        <p>Analysing flower measurements…</p>
    `;

    try {
        let data = null;

        if (IS_LOCAL_HOST) {
            try {
                const response = await fetch(API_URL, {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(inputData)
                });
                const json = await response.json();
                if (!response.ok) {
                    throw new Error(json.error || "Prediction failed");
                }
                data = json;
            } catch (apiError) {
                if (window.IRIS_MODEL_DATA) {
                    data = predictLocally(inputData);
                } else {
                    throw apiError;
                }
            }
        } else {
            data = predictLocally(inputData);
        }

        renderPrediction(data, inputData);
    } catch (error) {
        result.className = "result-panel result-error";
        result.innerHTML = `
            <h3>Unable to Reach Prediction Server</h3>
            <p>${error.message}. Make sure the Flask backend is running on <code>http://localhost:5000</code>.</p>
        `;
    } finally {
        predictBtn.disabled = false;
    }
}

function resetForm() {
    setFieldValues(PRESETS.setosa, "setosa");
    setResultIdle();
}

document.addEventListener("DOMContentLoaded", () => {
    // Wire up synchronized sliders and number inputs
    FIELDS.forEach((field) => {
        const numInput = document.getElementById(field);
        const rangeInput = document.getElementById(`${field}_range`);

        paintRangeTrack(rangeInput);

        rangeInput.addEventListener("input", () => {
            numInput.value = Number(rangeInput.value).toFixed(1);
            paintRangeTrack(rangeInput);
            clearPresetHighlight();
        });

        numInput.addEventListener("input", () => {
            const v = Number(numInput.value);
            if (Number.isFinite(v)) {
                rangeInput.value = v;
                paintRangeTrack(rangeInput);
            }
            clearPresetHighlight();
        });
    });

    // Preset buttons inside classifier
    document.querySelectorAll(".preset-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
            const key = pill.dataset.preset;
            if (PRESETS[key]) {
                setFieldValues(PRESETS[key], key);
                predictFlower();
            }
        });
    });

    // Load buttons inside species cards
    document.querySelectorAll("[data-load-species]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const key = btn.dataset.loadSpecies;
            if (PRESETS[key]) {
                setFieldValues(PRESETS[key], key);
                document.getElementById("predict").scrollIntoView({ behavior: "smooth" });
                predictFlower();
            }
        });
    });

    document.getElementById("predict-btn").addEventListener("click", predictFlower);
    document.getElementById("reset-btn").addEventListener("click", resetForm);

    // Navbar scroll elevation
    const navbar = document.getElementById("navbar");
    window.addEventListener("scroll", () => {
        navbar.classList.toggle("scrolled", window.scrollY > 24);
    });

    // Subtle scroll-reveal
    const observer = new IntersectionObserver(
        (entries) => {
            entries.forEach((entry) => {
                if (entry.isIntersecting) {
                    entry.target.classList.add("visible");
                    observer.unobserve(entry.target);
                }
            });
        },
        { threshold: 0.12 }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));

    // Set initial preset highlight and trigger initial live prediction
    setFieldValues(PRESETS.setosa, "setosa");
    predictFlower();
});
