"""Cuenta las operaciones del grafo ONNX desplegado (sin cargar los pesos). Uso: python3 cuenta_onnx.py MODELO.onnx"""
import onnx, sys, collections, json
m=onnx.load(sys.argv[1],load_external_data=False); g=m.graph
print('opset',[(o.domain,o.version) for o in m.opset_import]); 
f=lambda v:[d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
print('entrada',[(v.name,f(v)) for v in g.input],'salida',[(v.name,f(v)) for v in g.output])
print(collections.Counter(n.op_type for n in g.node))
D={i.name:list(i.dims) for i in g.initializer}
import math
print('parametros en inicializadores',sum(math.prod(v) for v in D.values()))
s=onnx.shape_inference.infer_shapes(m); S={v.name:f(v) for v in list(s.graph.value_info)+list(s.graph.output)+list(s.graph.input)}
tot=0; par=collections.Counter(); mac=collections.Counter(); K=collections.Counter(); niv=collections.Counter()
for n in g.node:
    a={x.name:(list(x.ints) or x.i) for x in n.attribute}
    if n.op_type in('Conv','ConvTranspose'):
        w=D[n.input[1]]; out=S[n.output[0]]; inn=S[n.input[0]]
        if n.op_type=='Conv': c=out[2]*out[3]*w[0]*w[1]*w[2]*w[3]//a.get('group',1)
        else: c=inn[2]*inn[3]*w[0]*w[1]*w[2]*w[3]
        K[(n.op_type,tuple(w[2:]),tuple(a.get('strides',[])))]+=1
        mac[n.op_type]+=c; tot+=c; niv[out[2]]+=c
    for i in n.input:
        if i in D: par[n.op_type]+=math.prod(D[i])
print(K); print('MAC',tot,mac); print('por resolucion',{k:round(100*v/tot,1) for k,v in niv.items()}); print('param por op',par, sum(par.values()))
print([ (n.op_type) for n in g.node][:14])
for n in g.node:
    if n.op_type=='InstanceNormalization': print([ (i,D.get(i)) for i in n.input]); break
