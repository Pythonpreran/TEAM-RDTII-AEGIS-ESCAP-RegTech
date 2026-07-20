/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          purple: '#5B2D8E',
          pink: '#E94E77',
          orange: '#F59E0B',
          teal: '#009B9E',
          dark: '#1E1B2E',
        },
      },
      backgroundImage: {
        'gradient-brand': 'linear-gradient(135deg, #5B2D8E 0%, #E94E77 50%, #F59E0B 100%)',
        'gradient-header': 'linear-gradient(135deg, #1E1B2E 0%, #2D1B4E 50%, #5B2D8E 100%)',
        'gradient-card': 'linear-gradient(180deg, #ffffff 0%, #f8f7ff 100%)',
        'gradient-accent': 'linear-gradient(90deg, #5B2D8E, #E94E77, #F59E0B)',
      },
      animation: {
        'fade-in': 'fadeIn 0.5s ease-out',
        'slide-up': 'slideUp 0.4s ease-out',
        'slide-down': 'slideDown 0.3s ease-out',
        'pulse-slow': 'pulse 3s infinite',
        'shimmer': 'shimmer 2s infinite linear',
        'float': 'float 3s ease-in-out infinite',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        slideUp: {
          '0%': { opacity: '0', transform: 'translateY(20px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        slideDown: {
          '0%': { opacity: '0', transform: 'translateY(-10px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
        float: {
          '0%, 100%': { transform: 'translateY(0)' },
          '50%': { transform: 'translateY(-6px)' },
        },
      },
      boxShadow: {
        'brand': '0 4px 20px rgba(91, 45, 142, 0.15)',
        'card': '0 2px 12px rgba(0, 0, 0, 0.06)',
        'card-hover': '0 8px 30px rgba(91, 45, 142, 0.12)',
        'glow': '0 0 20px rgba(233, 78, 119, 0.3)',
      },
    },
  },
  plugins: [],
};
