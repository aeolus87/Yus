'use strict';
// Owned pure wrapper specification; JSON-compatible inputs only.
const assert=require('node:assert/strict');
const asciiText=value=>{if(typeof value!=='string'||!/^[\x00-\x7f]*$/.test(value))throw Error('ASCII text required');return value;};
const numbers=value=>{if(!Array.isArray(value)||!value.every(Number.isSafeInteger))throw Error('safe-integer array required');return value;};
const count=n=>{if(!Number.isSafeInteger(n)||n<0)throw Error('nonnegative safe integer count required');return n;};
const object=value=>{if(!value||Array.isArray(value)||typeof value!=='object'||Object.getPrototypeOf(value)!==Object.prototype)throw Error('plain JSON object required');return value;};
const operations={
 utf8_text_to_hex:value=>Buffer.from(asciiText(value),'utf8').toString('hex'),
 utf8_text_to_base64:value=>Buffer.from(asciiText(value),'utf8').toString('base64'),
 object_own_keys:value=>Object.keys(object(value)),
 object_own_values:value=>Object.values(object(value)),
 last_positive_value:value=>{const found=numbers(value).findLast(x=>x>0);return found===undefined?null:found;},
 last_positive_position:value=>numbers(value).findLastIndex(x=>x>0),
 array_prefix:({values,n})=>numbers(values).slice(0,count(n)),
 array_suffix_after:({values,n})=>numbers(values).slice(count(n))
};
module.exports=operations;
if(require.main===module){
 const fixtures=[['utf8_text_to_hex','Hi!','486921'],['utf8_text_to_base64','Hi!','SGkh'],['object_own_keys',{red:9,blue:4},['red','blue']],['object_own_values',{red:9,blue:4},[9,4]],['last_positive_value',[7,-1,3,-2],3],['last_positive_position',[7,-1,3,-2],2],['array_prefix',{values:[8,6,4,2],n:2},[8,6]],['array_suffix_after',{values:[8,6,4,2],n:2},[4,2]]];
 for(const [operation,input,expected]of fixtures){const actual=operations[operation](input);assert.deepStrictEqual(actual,expected);console.log(JSON.stringify({operation,input,expected,actual,matched:true}));}
}
