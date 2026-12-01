/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        research: {
          navy: "#0f172a",
          dark: "#1e293b",
          body: "#334155",
          muted: "#64748b",
          border: "#e2e8f0",
          light: "#f8fafc",
          card: "#ffffff",
          blue: "#0284c7",
          blueHover: "#0369a1",
          blueLight: "#f0f9ff",
          teal: "#0d9488",
          tealLight: "#f0fdfa",
          green: "#16a34a",
          greenLight: "#f0fdf4",
          coral: "#e11d48",
          coralLight: "#fff1f2"
        }
      }
    },
  },
  plugins: [],
}
