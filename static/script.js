/**
 * House Price Prediction — Frontend Logic
 * =========================================
 * Handles form submission, API communication, and result display
 */

document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('prediction-form');
  const btnPredict = document.getElementById('btn-predict');
  const resultPlaceholder = document.getElementById('result-placeholder');
  const resultContent = document.getElementById('result-content');
  const errorMessage = document.getElementById('error-message');
  const locationSelect = document.getElementById('location');

  // ─── Load locations dynamically ──────────────────────────────────────
  async function loadLocations() {
    try {
      const res = await fetch('/api/locations');
      const data = await res.json();
      if (data.locations && data.locations.length > 0) {
        locationSelect.innerHTML = '<option value="" disabled selected>Choose a location</option>';
        data.locations.forEach(loc => {
          const option = document.createElement('option');
          option.value = loc;
          option.textContent = loc;
          locationSelect.appendChild(option);
        });
      }
    } catch (err) {
      console.error('Failed to load locations:', err);
    }
  }

  loadLocations();

  // ─── Form submission ─────────────────────────────────────────────────
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    hideError();

    const area_sqft = document.getElementById('area_sqft').value;
    const bedrooms = document.getElementById('bedrooms').value;
    const bathrooms = document.getElementById('bathrooms').value;
    const location = document.getElementById('location').value;

    // Client-side validation
    if (!area_sqft || !bedrooms || !bathrooms || !location) {
      showError('Please fill in all fields.');
      return;
    }

    if (parseFloat(area_sqft) < 100 || parseFloat(area_sqft) > 10000) {
      showError('Area must be between 100 and 10,000 sq.ft.');
      return;
    }

    // Set loading state
    setLoading(true);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          area_sqft: parseFloat(area_sqft),
          bedrooms: parseInt(bedrooms),
          bathrooms: parseInt(bathrooms),
          location: location
        })
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        showError(data.error || 'Something went wrong. Please try again.');
        return;
      }

      displayResult(data);

    } catch (err) {
      showError('Network error. Please check if the server is running.');
      console.error(err);
    } finally {
      setLoading(false);
    }
  });

  // ─── Display result ──────────────────────────────────────────────────
  function displayResult(data) {
    // Hide placeholder, show result
    resultPlaceholder.style.display = 'none';
    resultContent.classList.add('visible');

    // Animate price with counter effect
    const priceEl = document.getElementById('price-value');
    const targetPrice = data.predicted_price;
    animateCounter(priceEl, targetPrice);

    // Confidence range
    document.getElementById('conf-low').textContent = data.confidence_range.formatted_low;
    document.getElementById('conf-high').textContent = data.confidence_range.formatted_high;

    // Input summary
    document.getElementById('sum-area').textContent = `${data.input.area_sqft.toLocaleString()} sq.ft`;
    document.getElementById('sum-bedrooms').textContent = data.input.bedrooms === 0 ? 'RK' : `${data.input.bedrooms} BHK`;
    document.getElementById('sum-bathrooms').textContent = data.input.bathrooms;
    document.getElementById('sum-location').textContent = data.input.location;
  }

  // ─── Number counter animation ────────────────────────────────────────
  function animateCounter(element, target) {
    const duration = 1200;
    const startTime = performance.now();
    const startVal = 0;

    function update(currentTime) {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);
      // Ease-out cubic
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = startVal + (target - startVal) * eased;
      element.textContent = `₹${current.toFixed(2)}`;

      if (progress < 1) {
        requestAnimationFrame(update);
      } else {
        element.textContent = `₹${target.toFixed(2)}`;
      }
    }

    requestAnimationFrame(update);
  }

  // ─── Loading state ───────────────────────────────────────────────────
  function setLoading(isLoading) {
    if (isLoading) {
      btnPredict.classList.add('loading');
      btnPredict.disabled = true;
    } else {
      btnPredict.classList.remove('loading');
      btnPredict.disabled = false;
    }
  }

  // ─── Error handling ──────────────────────────────────────────────────
  function showError(message) {
    errorMessage.querySelector('.error-text').textContent = message;
    errorMessage.classList.add('visible');
  }

  function hideError() {
    errorMessage.classList.remove('visible');
  }

  // ─── Input micro-interactions ────────────────────────────────────────
  document.querySelectorAll('.form-input, .form-select').forEach(input => {
    input.addEventListener('focus', () => {
      input.closest('.form-group').classList.add('focused');
    });
    input.addEventListener('blur', () => {
      input.closest('.form-group').classList.remove('focused');
    });
  });
});
