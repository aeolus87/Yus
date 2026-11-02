// Owned pure wrapper specification; it does not expose whole native APIs.
package main
import("strings";"encoding/json";"fmt")
func ascii(s string) string {for _,r:=range s {if r>127 {panic("ASCII text required")}};return s}
func asciiUppercase(s string)string{return strings.ToUpper(ascii(s))}
func asciiLowercase(s string)string{return strings.ToLower(ascii(s))}
func countSubstring(s,needle string)int{if needle==""{panic("nonempty needle required")};return strings.Count(ascii(s),ascii(needle))}
func replaceSubstringAll(s,needle,replacement string)string{if needle==""{panic("nonempty needle required")};return strings.ReplaceAll(ascii(s),ascii(needle),ascii(replacement))}
func main(){
 fixtures:=[]struct{Op string;Input interface{};Actual interface{};Expected interface{}}{
 {"ascii_uppercase","Hi aZ!",asciiUppercase("Hi aZ!"),"HI AZ!"},
 {"ascii_lowercase","Hi aZ!",asciiLowercase("Hi aZ!"),"hi az!"},
 {"count_substring",[]string{"banana","an"},countSubstring("banana","an"),2},
 {"replace_substring_all",[]string{"banana","an","X"},replaceSubstringAll("banana","an","X"),"bXXa"},
 }
 for _,f:=range fixtures{a,_:=json.Marshal(f.Actual);e,_:=json.Marshal(f.Expected);if string(a)!=string(e){panic("fixture mismatch")};b,_:=json.Marshal(map[string]interface{}{"operation":f.Op,"input":f.Input,"actual":f.Actual,"expected":f.Expected,"matched":true});fmt.Println(string(b))}
}
