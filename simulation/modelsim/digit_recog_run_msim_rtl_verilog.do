transcript on
if {[file exists rtl_work]} {
	vdel -lib rtl_work -all
}
vlib rtl_work
vmap work rtl_work

vlog -vlog01compat -work work +incdir+/home/adi/neuro_quant/codes {/home/adi/neuro_quant/codes/mnist_top.v}

