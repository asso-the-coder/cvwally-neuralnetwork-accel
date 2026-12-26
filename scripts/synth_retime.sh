#!/usr/bin/env bash
# Re-time netlists that an earlier run_synth.sh left on the workstation (no new synthesis), to separate
# logic delay from Design Compiler's estimated wire delay. Run it in the unpacked bundle directory that
# holds cvw/synthDC/runs, with the same environment as run_synth.sh:
#
#   bash synth_retime.sh [core:MHz ...]        # default: base:200 x2:175 x2:250 x3:175 x3:250
#
# For each netlist it writes, under retime_<time>/: the worst path, the worst path through the hwloop unit
# (X3), the largest single delay step on the worst path with its delay calculation, and then the same paths
# with wire delay switched off. A command the installed tool lacks is logged and skipped.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ -n ${SAED32:-} && -d $SAED32 ]] || { echo 'SAED32 is not set (course setup step 3)'; exit 1; }
command -v dc_shell-xg-t > /dev/null || { echo 'dc_shell-xg-t is not on PATH (course setup step 3)'; exit 1; }
[[ -d $here/cvw/synthDC/runs ]] || { echo "no cvw/synthDC/runs next to this script"; exit 1; }
(( $# )) || set -- base:200 x2:175 x2:250 x3:175 x3:250
out="$here/retime_$(date +%Y%m%d%H%M%S)"
mkdir -p "$out"
cat > "$out/retime.tcl" <<'TCL'
set out $::env(RT_OUT)
set tag $::env(RT_TAG)
proc attempt {file cmd} {
    if {[catch {uplevel #0 [list redirect -append $file $cmd]} msg]} {
        redirect -append $file {echo "SKIPPED: $::cmd_text"}
    }
}
proc paths {file} {
    set ::cmd_text "report_timing"
    attempt $file {report_timing -path full -delay max -input_pins -nets -transition_time -capacitance -max_paths 1}
    set cells [get_cells -hierarchical -quiet -filter {ref_name =~ hwloop*}]
    if {[sizeof_collection $cells] > 0} {
        set ::hw_pins [get_pins -quiet -of_objects $cells]
        redirect -append $file {echo "==== worst path through hwloop ===="}
        set ::cmd_text "report_timing -through hwloop"
        attempt $file {report_timing -path full -delay max -input_pins -nets -transition_time -capacitance -max_paths 1 -through $::hw_pins}
    }
}
catch {open_mw_lib $::env(RT_MW)}
if {[catch {set_tlu_plus_files -max_tluplus $MAX_TLU_FILE -min_tluplus $MIN_TLU_FILE -tech2itf_map $PRS_MAP_FILE}]} {
    echo "set_tlu_plus_files failed"
}
read_file -format ddc $::env(RT_DDC)
link
redirect $out/$tag.with_wires.rep {echo "netlist: $::env(RT_DDC)"}
paths $out/$tag.with_wires.rep
# Largest step between neighbouring points of the worst path.
if {[catch {
    set path [get_timing_paths -delay_type max -max_paths 1]
    set prev "" ; set prev_at 0 ; set best 0 ; set from "" ; set to ""
    foreach_in_collection p [get_attribute $path points] {
        set obj [get_attribute $p object] ; set at [get_attribute $p arrival]
        if {$prev ne "" && $at - $prev_at > $best} {
            set best [expr {$at - $prev_at}] ; set from $prev ; set to $obj
        }
        set prev $obj ; set prev_at $at
    }
    set ::rt_from $from ; set ::rt_to $to
    redirect $out/$tag.step.rep {echo "largest step: $best ns, [get_object_name $::rt_from] -> [get_object_name $::rt_to]"}
    redirect -append $out/$tag.step.rep {report_delay_calculation -from $::rt_from -to $::rt_to}
} msg]} { redirect -append $out/$tag.step.rep {echo "SKIPPED: $msg"} }
redirect $out/$tag.man.rep {catch {man set_zero_interconnect_delay_mode}}
redirect $out/$tag.no_wires.rep {echo "netlist: $::env(RT_DDC)"}
if {[catch {set_zero_interconnect_delay_mode true} msg]} {
    redirect -append $out/$tag.no_wires.rep {echo "SKIPPED: set_zero_interconnect_delay_mode: $msg"}
} else {
    paths $out/$tag.no_wires.rep
}
quit
TCL
cd "$here/cvw/synthDC"
export WALLY="$here/cvw" TECH=saed32psyn
pids=() tags=()
collect() { # wait in this shell (not in a pipeline: a subshell cannot wait for our children)
    local i result
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then result=done; else result=FAIL; fi
        echo "$result ${tags[$i]}" >> "$out/status.txt"; echo "$result ${tags[$i]}"
    done
    pids=() tags=()
}
for want in "$@"; do
    core=${want%%:*} mhz=${want#*:}
    ddc=$(find runs -path "*_syn_rv64imc_${core}_orig_*_${mhz}_MHz_*/mapped/*.ddc" | sort | tail -n 1)
    if [[ -z $ddc ]]; then echo "MISSING netlist $want" | tee -a "$out/status.txt"; continue; fi
    dir=$(dirname "$(dirname "$ddc")")
    # Work on a copy: opening a Milkyway library locks it, and the original runs must stay untouched.
    tag="${core}_${mhz}"
    mw=$(find "$dir" -maxdepth 1 -type d -name 'wallypipelinedcore*' | head -n 1)
    if [[ -n $mw ]]; then cp -r "$mw" "$out/$tag.mw"; fi
    RT_OUT="$out" RT_TAG="$tag" RT_DDC="$ddc" RT_MW="$out/$tag.mw" \
        dc_shell-xg-t -64bit -topographical_mode -f "$out/retime.tcl" > "$out/$tag.log" 2>&1 &
    pids+=("$!") tags+=("$tag")
    if (( ${#pids[@]} == 3 )); then
        collect
    fi
done
collect
rm -rf "$out"/*.mw
tar -czf "$out.tar.gz" -C "$here" "$(basename "$out")"
echo "Copy back: $out.tar.gz"
