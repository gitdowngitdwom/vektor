# 1 January, early: what still waits after the bigger Qwen, in the order in which it matters (Mac, one after the other)
cd "${0:h}/.."; export FRONT=${FRONT:---next}
show() { for f in "$@"; do print "== $f"; tr '\r' '\n' < runs/$f.log | grep -v "Loading weights\|waiting" | grep "right \|one turn\|by itself\|one of the ends\| s (\|done\|Error\|not started" | tail -5 | cut -c1-420; done; date; }
case $1 in
tree) zsh jobs/tree-mac.sh 1; show threads-tree threads-tree-other;;                                                    # four threads, and one nod at the end
english) zsh jobs/step-mac.sh 2; show threads-step-a-sentence threads-step-other-a-sentence threads-step-other-words-untold;;   # an English sentence, when both know the question and the step
second) zsh jobs/tree-mac.sh 3; show threads-alone-other-a-sentence;;                                                    # a second opinion of the same Qwen
sentence) zsh jobs/points-mac.sh 7; show ten-knows-sentence threads-nods-sentence threads-nods-sentence-other;;          # the nod with a plan in English
words) zsh jobs/points-mac.sh 5; show ten-knows-words threads-nods-words threads-nods-words-other;;                      # the nod without signs
big-tree) zsh jobs/tree-mac.sh 2; show threads-big-tree threads-big-tree-other;;
pace) zsh jobs/points-mac.sh 6; show pace-nods pace-alone-quotes;;                                                       # the small ones by the stopwatch
esac
