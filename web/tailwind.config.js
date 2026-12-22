/** Design tokens of the approved mockups. `colors` is replaced, not extended:
 * no other color exists in the build. */
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    colors: {
      transparent: 'transparent',
      page: '#F5F5F4',
      surface: '#FFFFFF',
      ink: '#141414',
      secondary: '#525252',
      caption: '#737373',
      muted: '#A3A3A3',
      line: '#D4D4D4',
      'line-soft': '#E5E5E5',
    },
    fontFamily: {
      sans: ['Inter', '"Inter Fallback"', 'Arial', 'sans-serif'],
    },
    fontSize: {
      title: ['28px', { lineHeight: '36px', fontWeight: '700' }],
      section: ['18px', { lineHeight: '26px', fontWeight: '700' }],
      body: ['14px', { lineHeight: '20px' }],
      note: ['13px', { lineHeight: '18px' }],
      label: ['12px', { lineHeight: '16px' }],
    },
    borderRadius: {
      none: '0',
      control: '8px',
      card: '12px',
      pill: '999px',
    },
    letterSpacing: {
      normal: '0',
      label: '0.04em',
      brand: '0.12em',
    },
    extend: {},
  },
  plugins: [],
};
