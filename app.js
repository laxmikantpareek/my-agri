// Clear an individual server-side validation message as the user edits its field.
document.querySelectorAll('input[aria-invalid="true"]').forEach(input => {
  input.addEventListener('input', () => {
    input.removeAttribute('aria-invalid');
    const message = document.getElementById(input.id + '-error');
    if (message) message.remove();
    input.removeAttribute('aria-describedby');
  });
});
