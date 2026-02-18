import axios from 'axios';

// In Docker: frontend nginx proxies /api/* to api_gateway:8000
// In local dev: direct to localhost:8000
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 120000, // 2 min timeout for LLM calls
});

export const apiClient = {
  // Health & Status
  getHealth: () => api.get('/health'),
  getStatus: () => api.get('/status'),
  
  // PDF Management
  uploadPDF: (file, onProgress) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post('/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (progressEvent) => {
        if (onProgress) {
          const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(percentCompleted);
        }
      },
    });
  },
  
  listPDFs: () => api.get('/pdfs'),
  
  deletePDF: (filename) => api.delete(`/pdfs/${encodeURIComponent(filename)}`),
  
  // Query
  query: (question, chatHistory = [], useConversation = true) => 
    api.post('/query', {
      question,
      chat_history: chatHistory,
      use_conversation: useConversation,
    }),
  
  // Clear
  clearDatabase: (clearAll = false) => 
    api.post('/clear', { clear_all: clearAll }),
  
  // Stats
  getStats: () => api.get('/stats'),
  
  resetStats: () => api.post('/stats/reset'),
};

export default api;
