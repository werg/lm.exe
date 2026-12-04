"""Reconstruct executable interpreter sources using source-coordinate edits to exposed holes."""
import json


def assemble(scaffold,slots,answer):
    if not slots:
        return answer
    patches=json.loads(answer) if isinstance(answer,str) else answer
    if not isinstance(patches,dict) or set(patches)!=set(slots):
        raise ValueError("submit exactly one body string for each declared hole")
    result=[]
    cursor=0
    for name in sorted(slots,key=lambda name:slots[name][0]):
        start,end=slots[name]
        if (not isinstance(patches[name],str) or not patches[name].strip() or
                not 0<=cursor<=start<end<=len(scaffold) or scaffold[start:end]!="/* hole "+name+" */"):
            raise ValueError("invalid interpreter body or scaffold position")
        result.extend((scaffold[cursor:start],patches[name]))
        cursor=end
    return "".join(result)+scaffold[cursor:]
