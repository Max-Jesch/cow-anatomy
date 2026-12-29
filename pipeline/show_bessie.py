import json,sys; sys.path.insert(0,'pipeline'); from r import render
R=json.load(open('out/bessie_parts.json'))
col={'bone':[.9,.86,.74],'Cartilage':[.6,.75,.85],'skull':[.9,.86,.74],'Tooth':[1,1,.95]}
render([dict(file=f"out/bessie/{r['name']}.npz",color=col[r['name'].split('__')[1]]) for r in R if r['name'].startswith('Skeletal')],'refs/bessie_skel',('left','front','rear','q'))
oc={'liver':[.5,.15,.12],'stomach':[.8,.6,.45],'duodenum':[.85,.55,.5],'lungs':[.9,.6,.6],'spleen':[.45,.2,.35],'kidney':[.6,.2,.15]}
render([dict(file=f"out/bessie/{r['name']}.npz",color=oc.get(r['name'].split('__')[1],[.8,.75,.6])) for r in R if r['name'].split('__')[0] in('Digestive_system','Respiratory_system','Urinary_Reproductive_System')],'refs/bessie_org',('left','right'))
