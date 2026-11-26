import React from "react";

interface IconProps {
  className?: string;
}

const baseSvgProps = {
  width: 16,
  height: 16,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

export const BrandMarkIcon: React.FC<IconProps> = ({ className }) => (
  <svg
    width={20}
    height={20}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth={2.1}
    strokeLinecap="round"
    strokeLinejoin="round"
    aria-hidden="true"
    className={className}
  >
    <path d="M6.5 17.5V6.5L17.5 17.5V6.5" />
    <circle cx="6.5" cy="6.5" r="1.65" fill="currentColor" stroke="none" />
    <circle cx="6.5" cy="17.5" r="1.65" fill="currentColor" stroke="none" />
    <circle cx="17.5" cy="6.5" r="1.65" fill="currentColor" stroke="none" />
    <circle cx="17.5" cy="17.5" r="1.65" fill="currentColor" stroke="none" />
  </svg>
);

export const PlayIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <polygon points="4.5,3 12.5,8 4.5,13" />
  </svg>
);

export const LayersIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M8 2.5 14 5.5 8 8.5 2 5.5 8 2.5Z" />
    <path d="M2 8.2 8 11.2 14 8.2" />
    <path d="M2 10.8 8 13.8 14 10.8" />
  </svg>
);

export const ActivityIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M1.5 8.5h2.7l1.8-4.5 2.5 8 1.9-3.5h4.1" />
  </svg>
);

export const CpuIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <rect x="4" y="4" width="8" height="8" rx="1" />
    <path d="M6 1.8V4M10 1.8V4M6 12v2.2M10 12v2.2M1.8 6H4M1.8 10H4M12 6h2.2M12 10h2.2" />
  </svg>
);

export const PackageIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M8 1.8 13.5 4.8v6.4L8 14.2l-5.5-3V4.8L8 1.8Z" />
    <path d="M2.5 4.8 8 7.8l5.5-3M8 7.8v6.4" />
  </svg>
);

export const RefreshIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M13.2 5.5A5.5 5.5 0 0 0 3.4 4.7M2.8 10.5A5.5 5.5 0 0 0 12.6 11.3" />
    <path d="M13.5 2.8v2.8h-2.8M2.5 13.2v-2.8h2.8" />
  </svg>
);

export const ShieldCheckIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M8 1.8 13 3.8v3.7c0 3.2-2.1 5.6-5 6.7-2.9-1.1-5-3.5-5-6.7V3.8L8 1.8Z" />
    <path d="M5.7 8.1 7.3 9.7l3.2-3.4" />
  </svg>
);

export const AlertCircleIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <circle cx="8" cy="8" r="6" />
    <path d="M8 5.2v3.3M8 10.9h.01" />
  </svg>
);

export const PlusIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M8 3.2v9.6M3.2 8h9.6" />
  </svg>
);

export const TrashIcon: React.FC<IconProps> = ({ className }) => (
  <svg {...baseSvgProps} className={className}>
    <path d="M2.8 4.2h10.4M6 4.2V2.8h4v1.4M4.5 4.2l.6 9h5.8l.6-9" />
  </svg>
);
