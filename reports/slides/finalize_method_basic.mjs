import fs from 'node:fs/promises';
import { finalizePresentation } from 'file:///C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/presentations/container_tools/artifact_tool_utils.mjs';
const root='C:/workspace/project/ABC2027';
const skill='C:/Users/admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1025.11240/skills/presentations';
const req=JSON.parse(await fs.readFile(root+'/tmp/slides_method_basic/requirements.json','utf8'));
const result=await finalizePresentation({
 workspaceDir:root,
 candidatePath:root+'/tmp/slides_method_basic/candidate.pptx',
 finalPath:root+'/reports/slides/output/ABC2027_phuong_phap_va_ket_qua_vi.pptx',
 pythonExecutable:'C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...req.requiredNativeTableOwnerSlides.flatMap(n=>['--require-native-table-slide',String(n)])],
 requiredNativeTableOwnerSlides:req.requiredNativeTableOwnerSlides,
 fontPolicy:{basis:'design',families:['Arial']},
 verifyArtifactToolImport:true,
 receiptPath:root+'/tmp/slides_method_basic/validation.json'
});
console.log(JSON.stringify(result,null,2));
