function getCsrfToken() {
    const tokenElement = document.querySelector('meta[name="csrf-token"]');

    if (!tokenElement) {
        return "";
    }

    return tokenElement.getAttribute("content");
}


function showAiStatus(message, type) {
    const statusBox = document.getElementById("aiParserStatus");

    if (!statusBox) {
        return;
    }

    statusBox.innerHTML = `
        <div class="alert alert-${type}">
            ${message}
        </div>
    `;
}


function setTextContent(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value || "-";
    }
}


function renderIcdCodes(codes) {
    const list = document.getElementById("aiIcdList");

    if (!list) {
        return;
    }

    list.innerHTML = "";

    if (!codes || codes.length === 0) {
        list.innerHTML = "<li>No ICD-10 suggestions returned.</li>";
        return;
    }

    codes.forEach(function (item) {
        const li = document.createElement("li");
        li.textContent = `${item.code} - ${item.description} (${item.confidence})`;
        list.appendChild(li);
    });
}


async function parseClinicalNote() {
    const button = document.getElementById("aiParseButton");
    const textArea = document.getElementById("aiRawClinicalText");
    const resultBox = document.getElementById("aiParserResult");

    if (!button || !textArea) {
        return;
    }

    const patientId = button.dataset.patientId;
    const rawText = textArea.value.trim();

    if (!rawText) {
        showAiStatus("Please enter a raw clinical note first.", "warning");
        return;
    }

    button.disabled = true;
    button.textContent = "Parsing...";
    showAiStatus("AI is parsing the clinical note. Please wait...", "info");

    try {
        const response = await fetch(`/ai-layer/patients/${patientId}/parse-soap`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": getCsrfToken()
            },
            body: JSON.stringify({
                raw_text: rawText,
                save_to_emr: true
            })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "AI parser failed.");
        }

        setTextContent("aiSubjective", data.soap.subjective);
        setTextContent("aiObjective", data.soap.objective);
        setTextContent("aiAssessment", data.soap.assessment);
        setTextContent("aiPlan", data.soap.plan);
        renderIcdCodes(data.icd10_codes);

        if (resultBox) {
            resultBox.classList.remove("d-none");
        }

        showAiStatus(
            "AI SOAP note saved successfully. Refreshing EMR...",
            "success"
        );

        setTimeout(function () {
            window.location.reload();
        }, 1200);

    } catch (error) {
        showAiStatus(error.message, "danger");

    } finally {
        button.disabled = false;
        button.textContent = "Parse with AI and Save SOAP Note";
    }
}


document.addEventListener("DOMContentLoaded", function () {
    const button = document.getElementById("aiParseButton");

    if (button) {
        button.addEventListener("click", parseClinicalNote);
    }
});