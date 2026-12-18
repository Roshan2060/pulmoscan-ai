import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000",
  timeout: 120000,
});

export async function predictImage(file) {
  const formData = new FormData();

  formData.append("file", file);

  const response = await api.post("/predict", formData);

  return response.data;
}

export default api;
