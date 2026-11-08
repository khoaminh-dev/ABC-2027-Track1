import path from 'node:path';
import { finalizePresentation } from 'file:///C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/presentations/container_tools/artifact_tool_utils.mjs';

const ROOT='C:/workspace/project/ABC2027';
const BUILD=path.join(ROOT,'tmp/slides_pipeline_short');
const FINAL=path.join(ROOT,'reports/slides/output/ABC2027_pipeline_giai_thich_vi.pptx');
const SKILL='C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/presentations';
const result=await finalizePresentation({
  workspaceDir:ROOT,
  candidatePath:path.join(BUILD,'candidate.pptx'),
  finalPath:FINAL,
  pythonExecutable:'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
  integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],
  requiredNativeTableOwnerSlides:[],
  fontPolicy:{basis:'design',families:['Arial']},
  verifyArtifactToolImport:true,
  receiptPath:path.join(BUILD,'ABC2027_pipeline_giai_thich_vi.validation.json'),
  explicitTotalSlideCount:10,
  requiredNativeTableOwnerSlides:[],
  requiredNativeChartOwnerSlides:[]
});
console.log(JSON.stringify(result,null,2));

