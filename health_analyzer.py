def analyze_health(prediction, confidence):

    if prediction == "Healthy":
        return {
            "risk_level": "Low",
            "advice": "Normal condition. Maintain a healthy lifestyle."
        }

    elif prediction == "Stress":
        if confidence > 80:
            return {
                "risk_level": "High",
                "advice": "High stress detected. Take rest or consult a doctor."
            }
        else:
            return {
                "risk_level": "Medium",
                "advice": "Moderate stress. Try relaxation and meditation."
            }

    return {
        "risk_level": "Unknown",
        "advice": "Analysis not available."
    }