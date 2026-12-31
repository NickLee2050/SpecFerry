# Exercise remote compilation and package publication without an SDK or model.
mkdir package
printf '%s\n' 'int specferry_probe(void) { return 42; }' > input.c
cc -c input.c -o package/probe.o
test -s package/probe.o
(cd package && find probe.o -printf '%s\t%p\n' > payload.tsv)
