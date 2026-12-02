import axios from 'axios';

const AUTH_STORAGE_KEY = 'microscan_api_token';

export function getApiAuthToken() {
  try {
    return window.sessionStorage.getItem(AUTH_STORAGE_KEY) || '';
  } catch {
    return '';
  }
}

export function setApiAuthToken(token) {
  try {
    const trimmed = (token || '').trim();
    if (trimmed) {
      window.sessionStorage.setItem(AUTH_STORAGE_KEY, trimmed);
    } else {
      window.sessionStorage.removeItem(AUTH_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
}

function attachAuthToken(config) {
  const token = getApiAuthToken();
  if (token) {
    config.headers = config.headers || {};
    if (!config.headers['X-API-Key'] && !config.headers['Authorization']) {
      config.headers['X-API-Key'] = token;
    }
  }
  return config;
}

// Ensure direct axios calls across components also carry X-API-Key when configured
axios.interceptors.request.use(attachAuthToken);

// Create configured Axios instance
const apiClient = axios.create({
  baseURL: '', // Uses Vite proxy in development (/api -> http://127.0.0.1:8000)
  headers: {
    'Accept': 'application/json',
  },
  timeout: 60000, // 60s timeout for heavy image inference
});

apiClient.interceptors.request.use(attachAuthToken);

/**
 * Perform particle-level detection using YOLOv8
 * @param {File} file - Microscopy image file
 * @param {Object} options - Inference and calibration settings
 * @returns {Promise<Object>} API detection response
 */
export async function detectParticles(file, options = {}) {
  const {
    confidenceThreshold = 0.20,
    iouThreshold = 0.40,
    maxDetections = 515,
    generateAnnotatedImage = true,
    calibrationFactor = null,
    calibrationUnit = 'um',
    calibrationProfile = null,
  } = options;

  const formData = new FormData();
  formData.append('file', file);

  const params = {
    confidence_threshold: confidenceThreshold,
    iou_threshold: iouThreshold,
    max_detections: maxDetections,
    generate_annotated_image: generateAnnotatedImage,
  };

  if (calibrationFactor !== null && calibrationFactor !== undefined && calibrationFactor !== '' && !isNaN(Number(calibrationFactor))) {
    const factorNum = Number(calibrationFactor);
    if (factorNum > 0) {
      params.calibration_factor = factorNum;
      params.calibration_unit = calibrationUnit;
      if (calibrationProfile) {
        params.calibration_profile = calibrationProfile;
      }
    }
  }

  const response = await apiClient.post('/api/detect-particles', formData, {
    params,
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.data;
}

/**
 * Fetch particle detector architectural metadata and held-out test benchmarks
 * @returns {Promise<Object>}
 */
export async function getDetectorInfo() {
  const response = await apiClient.get('/api/detector-info');
  return response.data;
}

/**
 * System health and model availability check
 * @returns {Promise<Object>}
 */
export async function getHealth() {
  const response = await apiClient.get('/api/health');
  return response.data;
}

/**
 * Whole-slide classification (EfficientNet-B0 + Grad-CAM)
 * @param {File} file 
 * @returns {Promise<Object>}
 */
export async function analyzeSample(file) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await apiClient.post('/api/analyze', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return response.data;
}

/**
 * Fetch sample library for quick testing
 */
export async function getSamples() {
  const response = await apiClient.get('/api/samples');
  return response.data;
}

/**
 * Fetch classification history
 */
export async function getHistory(skip = 0, limit = 50) {
  const response = await apiClient.get('/api/history', { params: { skip, limit } });
  return response.data;
}

/**
 * Fetch aggregate statistics
 */
export async function getStatistics() {
  const response = await apiClient.get('/api/statistics');
  return response.data;
}

// -------------------------------------------------------------------------
// Phase 5 API: Scientific Calibration Protocol & Human Verification Layer
// -------------------------------------------------------------------------

/**
 * Calculate optical scale (um/px) using stage micrometer reference
 */
export async function calculateCalibration(knownDistanceUm, measuredDistancePx, objective = '10x') {
  const response = await apiClient.post('/api/calibration/calculate', {
    known_distance_um: Number(knownDistanceUm),
    measured_distance_px: Number(measuredDistancePx),
    objective_magnification: objective,
  });
  return response.data;
}

/**
 * Fetch saved laboratory calibration profiles
 */
export async function getCalibrationProfiles() {
  const response = await apiClient.get('/api/calibration/profiles');
  return response.data;
}

/**
 * Save new laboratory calibration profile
 */
export async function createCalibrationProfile(profileData) {
  const response = await apiClient.post('/api/calibration/profiles', profileData);
  return response.data;
}

/**
 * Submit human review decision (accepted, rejected, needs_review) for a detection item
 */
export async function submitHumanReview(sessionId, detectionId, decision, reviewerId = 'Human Reviewer', notes = '') {
  const response = await apiClient.post(`/api/detections/${sessionId}/review`, {
    detection_id: detectionId,
    decision,
    reviewer_id: reviewerId,
    notes,
  });
  return response.data;
}

/**
 * Manually add a missed particle
 */
export async function addManualParticle(sessionId, className, bbox, reviewerId = 'Human Reviewer', notes = '') {
  const response = await apiClient.post(`/api/detections/${sessionId}/manual-particle`, {
    class_name: className,
    bbox,
    reviewer_id: reviewerId,
    notes,
  });
  return response.data;
}

/**
 * Fetch detection session audit summary
 */
export async function getDetectionSession(sessionId) {
  const response = await apiClient.get(`/api/detections/${sessionId}`);
  return response.data;
}

export default {
  detectParticles,
  getDetectorInfo,
  getHealth,
  analyzeSample,
  getSamples,
  getHistory,
  getStatistics,
  calculateCalibration,
  getCalibrationProfiles,
  createCalibrationProfile,
  submitHumanReview,
  addManualParticle,
  getDetectionSession,
};

