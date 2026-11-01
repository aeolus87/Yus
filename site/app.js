'use strict';
const examples = {
 music: ['“How many minutes long is this song?”', 'Read music information', 'The user wants information about a song. They are not asking to start a countdown.'],
 remaining: ['“How many minutes are left on my timer?”', 'Read an existing timer', 'The user wants the remaining time on a timer that already exists. Creating another timer would do a different job.'],
 create: ['“Set a timer for five minutes.”', 'Create a new timer', 'The user wants to start a countdown. The duration is an instruction, rather than information they want to look up.']
};
document.querySelectorAll('input[name="example"]').forEach(input => input.addEventListener('change', () => {
 const value = examples[input.value];
 ['query','action','explanation'].forEach((id,index) => { document.getElementById(id).textContent = value[index]; });
}));
