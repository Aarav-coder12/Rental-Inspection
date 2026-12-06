// Show loading overlay while an image is being analysed / a report generated.
document.querySelectorAll('form[data-loading]').forEach(f => {
  f.addEventListener('submit', () => {
    if (f.checkValidity()) document.getElementById('loading').style.display = 'flex';
  });
});
// Client-side image check (server re-validates).
const fileInput = document.getElementById('image');
if (fileInput) fileInput.addEventListener('change', () => {
  const f = fileInput.files[0], prev = document.getElementById('preview');
  if (!f) return;
  if (!/\.(jpe?g|png)$/i.test(f.name) || f.size > 10 * 1024 * 1024) {
    alert('Please choose a JPG/PNG image under 10 MB.'); fileInput.value = ''; prev.classList.add('d-none'); return;
  }
  prev.src = URL.createObjectURL(f); prev.classList.remove('d-none');
});
