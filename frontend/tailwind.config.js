/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: { extend: {
    colors: { night: '#080d19', surface: '#101828', line: '#223148', blue: '#548cff', cyan: '#5ed6f6' },
    fontFamily: { sans: ['DM Sans', 'Inter', 'system-ui', 'sans-serif'], display: ['Space Grotesk', 'DM Sans', 'sans-serif'] },
  } },
  plugins: [],
};
