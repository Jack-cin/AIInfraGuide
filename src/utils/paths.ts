// 目的：导航路径工具——生成带站点 base（站点部署的子路径）前缀的站内链接。
// 预期结果：getPath('/guides/x') 在 base 为 /AIInfraGuide 时返回 '/AIInfraGuide/guides/x'；
//           本地开发 base 为 '/' 时原样返回 '/guides/x'，适配 GitHub Pages 子路径部署。
export function getPath(path: string): string {
  // import.meta.env.BASE_URL 来自 astro.config.mjs 的 base 配置（通常带末尾斜杠）。
  const base = import.meta.env.BASE_URL;
  // base 为根路径时直接返回；否则去掉 base 末尾斜杠后与 path 拼接。
  return base === '/' ? path : `${base.replace(/\/$/, '')}${path}`;
}
