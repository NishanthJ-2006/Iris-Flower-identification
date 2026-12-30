async function predictFlower() {

    const result = document.getElementById("result");

    const values = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width"
    ].map(id => Number(document.getElementById(id).value));

    if (values.some(value => !Number.isFinite(value) || value <= 0)) {
        result.innerHTML = "Please enter valid positive measurements.";
        return;
    }

    result.innerHTML = "Analysing flower measurements...";

    const inputData = {
        sepal_length: values[0],
        sepal_width: values[1],
        petal_length: values[2],
        petal_width: values[3]
    };

    try {

        // Replace this with your deployed backend URL
        const API_URL = "http://localhost:5000/predict";
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        result.innerHTML = `
            <h3>Prediction Successful</h3>
            <h2>${data.prediction}</h2>
            <p>Your Iris flower has been identified by the ML model.</p>
        `;

    } catch (error) {

        result.innerHTML = `
            <strong>Unable to connect to prediction server.</strong>
            <p>${error.message}</p>
        `;
    }
}

function resetForm() {

    document.getElementById("sepal_length").value = "5.1";
    document.getElementById("sepal_width").value = "3.5";
    document.getElementById("petal_length").value = "1.4";
    document.getElementById("petal_width").value = "0.2";

    document.getElementById("result").innerHTML =
        "Your prediction will appear here.";
}