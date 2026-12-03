export interface SceneInfo {
  id: number;
  key: string;
  name: string;
  description: string;
}

export const SCENES: SceneInfo[] = [
  {
    id: 0,
    key: '1',
    name: 'Studio Room',
    description: 'Interior room with ceiling apertures, skylight, and custom volumetric lights',
  },
  {
    id: 1,
    key: '2',
    name: 'Swarm',
    description: '9 orbiting coloured emissive spheres tracked in-frame with zero lag',
  },
  {
    id: 2,
    key: '3',
    name: 'Color Bleed',
    description: 'Warm ceiling area light bouncing off saturated RGB walls',
  },
  {
    id: 3,
    key: '4',
    name: 'Apertures',
    description: 'Hue-cycling emissive back panel shaped through wall holes',
  },
  {
    id: 4,
    key: '5',
    name: 'Neon Pulse',
    description: 'Pulsing opposing emissive walls reflected in the mirror primitives',
  },
];

export const NUM_SCENES = SCENES.length;
