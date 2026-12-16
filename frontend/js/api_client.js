const API_BASE_URL = "http://127.0.0.1:8000";

const SentinelAPI = {
  async checkHealth() {
    const response = await fetch(`${API_BASE_URL}/api/health`);
    if (!response.ok) {
      throw new Error("Backend health check failed");
    }
    return await response.json();
  },

  async analyzeJson({ url, text, explain }) {
    const response = await fetch(`${API_BASE_URL}/api/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: url || null,
        text: text || null,
        explain: Boolean(explain)
      })
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Failed to analyze threat payload");
    }
    return data;
  },

  async analyzeWithCsv({ url, text, explain, csvFile }) {
    const formData = new FormData();
    if (url) formData.append("url", url);
    if (text) formData.append("text", text);
    formData.append("explain", String(Boolean(explain)));
    formData.append("network_csv", csvFile);

    const response = await fetch(`${API_BASE_URL}/api/analyze/full-with-csv`, {
      method: "POST",
      body: formData
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "Failed to analyze CSV and threat payload");
    }
    return data;
  }
};