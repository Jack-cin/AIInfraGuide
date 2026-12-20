// 目的：TypeScript 环境类型声明——引入 Astro 自动生成的类型（.astro/types.d.ts）与 Astro 客户端类型，
//       让 import.meta.env（构建工具注入的环境变量对象，其中 BASE_URL 是站点部署的基础路径前缀）以及 .astro 组件导入在 TS 检查中获得正确类型提示。
// 预期结果：`astro check` / 编辑器不再报缺少 Astro 类型；此文件仅含类型引用，不产生任何运行时代码。
/// <reference path="../.astro/types.d.ts" />
/// <reference types="astro/client" />
