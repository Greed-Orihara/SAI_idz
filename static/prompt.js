const promptInput = document.querySelector('#prompt');
const feedback = document.querySelector('#feedback');
const suggestion = document.querySelector('#suggestion');
const corrected = document.querySelector('#corrected');
const model = document.querySelector('#model');
const imageFormat = document.querySelector('select[name=format]');
const operations = document.querySelectorAll('[data-operation]');
const submit = document.querySelector('#submit-render');
const csrf = document.querySelector('meta[name=csrf-token]').content;
let processing = false;

function updateButtons() {
  for (const button of operations) {
    button.disabled = processing || (button.id === 'recommend' && model.value !== 'auto');
  }
  submit.disabled = processing;
}

function clearFeedback() {
  suggestion.hidden = true;
  feedback.hidden = true;
}

model.addEventListener('change', () => {
  clearFeedback();
  updateButtons();
});
imageFormat.addEventListener('change', clearFeedback);
promptInput.addEventListener('input', clearFeedback);
document.querySelector('#accept').addEventListener('click', () => {
  promptInput.value = corrected.textContent;
  clearFeedback();
  promptInput.focus();
});

for (const button of operations) {
  button.addEventListener('click', async () => {
    const prompt = promptInput.value.trim();
    if (!promptInput.reportValidity() || !prompt) return;
    clearFeedback();
    processing = true;
    updateButtons();
    promptInput.readOnly = true;
    model.disabled = true;
    imageFormat.disabled = true;
    feedback.textContent = 'Обрабатываем запрос…';
    feedback.hidden = false;
    try {
      const response = await fetch('/prompt/' + button.dataset.operation, {
        method: 'POST',
        headers: {'X-CSRF-Token': csrf},
        body: new URLSearchParams({prompt, format: imageFormat.value}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      if (button.dataset.operation === 'correct' && result.text !== prompt) {
        corrected.textContent = result.text;
        suggestion.hidden = false;
        feedback.hidden = true;
      } else {
        feedback.textContent = button.dataset.operation === 'correct' ? 'Запрос уже подходит для генерации.' : result.text;
      }
    } catch (error) {
      feedback.textContent = error.message || 'Не удалось обработать запрос.';
    } finally {
      promptInput.readOnly = false;
      model.disabled = false;
      imageFormat.disabled = false;
      processing = false;
      updateButtons();
    }
  });
}
updateButtons();
