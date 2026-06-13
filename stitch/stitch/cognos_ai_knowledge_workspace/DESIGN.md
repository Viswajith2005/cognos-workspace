---
name: Cognos AI Knowledge Workspace
colors:
  surface: '#0d141a'
  surface-dim: '#0d141a'
  surface-bright: '#333a40'
  surface-container-lowest: '#080f15'
  surface-container-low: '#151c22'
  surface-container: '#192026'
  surface-container-high: '#242b31'
  surface-container-highest: '#2f363c'
  on-surface: '#dce3eb'
  on-surface-variant: '#bacbb9'
  inverse-surface: '#dce3eb'
  inverse-on-surface: '#2a3137'
  outline: '#859585'
  outline-variant: '#3b4a3d'
  surface-tint: '#00e475'
  primary: '#75ff9e'
  on-primary: '#003918'
  primary-container: '#00e676'
  on-primary-container: '#00612e'
  inverse-primary: '#006d35'
  secondary: '#d3fbff'
  on-secondary: '#00363a'
  secondary-container: '#00eefc'
  on-secondary-container: '#00686f'
  tertiary: '#e3e4e7'
  on-tertiary: '#2e3133'
  tertiary-container: '#c7c8cb'
  on-tertiary-container: '#525456'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#62ff96'
  primary-fixed-dim: '#00e475'
  on-primary-fixed: '#00210b'
  on-primary-fixed-variant: '#005226'
  secondary-fixed: '#7df4ff'
  secondary-fixed-dim: '#00dbe9'
  on-secondary-fixed: '#002022'
  on-secondary-fixed-variant: '#004f54'
  tertiary-fixed: '#e2e2e5'
  tertiary-fixed-dim: '#c5c6c9'
  on-tertiary-fixed: '#191c1e'
  on-tertiary-fixed-variant: '#454749'
  background: '#0d141a'
  on-background: '#dce3eb'
  surface-variant: '#2f363c'
typography:
  display-lg:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  label-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
    letterSpacing: 0.01em
  label-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  unit: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  2xl: 48px
  gutter: 24px
  margin-mobile: 16px
  margin-desktop: 40px
  max-width: 1440px
---

## Brand & Style
The design system is engineered for high-performance AI knowledge management, targeting developers and researchers who demand speed, precision, and visual clarity. The brand personality is technical, sophisticated, and hyper-modern.

The aesthetic leans heavily into **Corporate Minimalism** mixed with **Glassmorphism**. It draws inspiration from high-end productivity tools, utilizing a "Dark Mode First" philosophy. The emotional response should be one of focused calm and intellectual empowerment, achieved through deep matte surfaces, razor-sharp typography, and intentional "Electric" accents that signify AI activity and system intelligence.

## Colors
The palette is built on a foundation of "Matte Slate-Black" to reduce eye strain and maximize the vibrancy of accent colors. 

- **Primary (Electric Neon Green):** Reserved for high-priority actions, active states, and "AI Thinking" indicators. It represents vitality and system readiness.
- **Secondary (Cyan):** Used for data visualization, secondary highlights, and interactive links to provide a cool, technical contrast.
- **Surface & Borders:** We use a tiered charcoal system. The base background is deepest black, while cards sit one level above in dark charcoal. Borders provide the necessary definition without adding visual noise.

## Typography
This design system utilizes **Inter** exclusively to maintain a systematic and utilitarian feel. 

Headings use pure white (#FFFFFF) with tighter letter-spacing to create a sense of density and authority. Body text uses an off-white (#E2E8F0) to ensure readability and prevent the "vibrating" effect of white text on pure black. Labels and metadata should use a muted slate to establish a clear information hierarchy.

## Layout & Spacing
The layout follows a **Fixed Grid** philosophy for dashboard views and a **Fluid Content** model for document editing.

- **Desktop:** 12-column grid with 24px gutters. Content is centered with a max-width of 1440px.
- **Tablet:** 8-column grid with 20px gutters.
- **Mobile:** 4-column grid with 16px margins.

Spacing is strictly based on a 4px scale. Components should use 16px (md) or 24px (lg) padding to maintain an airy, premium feel despite the dark palette.

## Elevation & Depth
Depth is created through **Tonal Layering** and **Glassmorphism** rather than traditional heavy shadows.

1.  **Level 0 (Background):** Matte #06080A.
2.  **Level 1 (Cards/Panels):** #0F1319 with a 1px border of #1B2228. Apply a subtle backdrop-blur (12px) for overlays.
3.  **Level 2 (Modals/Popovers):** Surface #161B22. Use a "Micro-Shadow": `0 4px 20px rgba(0,0,0,0.5)` with a faint primary-color glow (`0 0 10px rgba(0,230,118,0.1)`) for active AI elements.

Avoid standard drop shadows on static elements; use border contrast to define shapes.

## Shapes
The design system adopts a **Rounded** shape language to soften the technical edge of the dark mode aesthetic.

- **Base Radius:** 8px (0.5rem) for buttons, inputs, and small components.
- **Container Radius:** 16px (1rem) for cards and main workspace panels.
- **Utility Radius:** 4px for small tags or checkboxes.

Consistent 16px corners on cards create a cohesive, "nested" appearance when elements are grouped within the workspace.

## Components
- **Buttons:** Primary buttons use a solid Electric Green background with black text for maximum contrast. Secondary buttons use a transparent background with a 1px border (#1B2228) and white text.
- **Input Fields:** Dark charcoal backgrounds (#0F1319) with a 1px border. On focus, the border transitions to Cyan with a subtle 2px outer glow.
- **Cards:** Use #0F1319 background. Headers within cards should have a subtle bottom border.
- **Chips/Badges:** Use low-opacity fills of the accent colors (e.g., Green at 10% opacity) with high-saturation text of the same color.
- **AI Workspace Specifics:** 
    - **Prompt Bar:** A floating, pill-shaped input with a glassmorphic background and a 1px Cyan border.
    - **Code Blocks:** Deep black background with mono-type and Cyan/Green syntax highlighting.