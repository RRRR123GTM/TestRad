import commonWgsl from '../shaders/common.wgsl?raw';
import cascadesWgsl from '../shaders/cascades.wgsl?raw';
import cascades3dWgsl from '../shaders/cascades_3d.wgsl?raw';
import probeGridWgsl from '../shaders/probe_grid.wgsl?raw';
import wallAtlasWgsl from '../shaders/wall_atlas.wgsl?raw';
import proxyAtlasWgsl from '../shaders/proxy_atlas.wgsl?raw';
import gbufferWgsl from '../shaders/gbuffer.wgsl?raw';
import gbufResolveWgsl from '../shaders/gbuf_resolve.wgsl?raw';
import ssaoWgsl from '../shaders/ssao.wgsl?raw';
import ssaoBlurWgsl from '../shaders/ssao_blur.wgsl?raw';
import volumetricWgsl from '../shaders/volumetric.wgsl?raw';
import imageWgsl from '../shaders/image.wgsl?raw';
import taaWgsl from '../shaders/taa.wgsl?raw';
import shadowWgsl from '../shaders/shadow.wgsl?raw';
import shadowSampleWgsl from '../shaders/shadow_sample.wgsl?raw';

export function cascadesSource(): string {
  return `${commonWgsl}\n${cascadesWgsl}`;
}

export function cascades3dSource(): string {
  return `${commonWgsl}\n${cascades3dWgsl}`;
}

export function probeGridSource(): string {
  return `${commonWgsl}\n${probeGridWgsl}`;
}

export function wallAtlasSource(): string {
  return `${commonWgsl}\n${wallAtlasWgsl}`;
}

export function proxyAtlasSource(): string {
  return `${commonWgsl}\n${proxyAtlasWgsl}`;
}

export function gbufferSource(): string {
  return `${commonWgsl}\n${gbufferWgsl}`;
}

export function gbufResolveSource(): string {
  return `${commonWgsl}\n${gbufResolveWgsl}`;
}

export function ssaoSource(): string {
  return `${commonWgsl}\n${ssaoWgsl}`;
}

export function ssaoBlurSource(): string {
  return `${commonWgsl}\n${ssaoBlurWgsl}`;
}

export function shadowSource(): string {
  return `${commonWgsl}\n${shadowWgsl}`;
}

export function volumetricSource(): string {
  return `${commonWgsl}\n${shadowSampleWgsl}\n${volumetricWgsl}`;
}

export function imageSource(): string {
  return `${commonWgsl}\n${shadowSampleWgsl}\n${imageWgsl}`;
}

export function taaSource(manualSrgbEncode = false): string {
  if (!manualSrgbEncode) {
    return `${commonWgsl}\n${taaWgsl}`;
  }
  const replaced = taaWgsl.replace(
    'let display_col = out_col;',
    'let display_col = pow(max(out_col, vec3f(0.0)), vec3f(1.0 / 2.2));',
  );
  return `${commonWgsl}\n${replaced}`;
}
